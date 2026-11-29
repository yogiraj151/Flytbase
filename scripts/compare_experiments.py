"""
Experiment comparison script.
Compares: rule-based vs mocked LLM extraction, keyword vs semantic search,
alert dedup on/off, throughput scaling.
Run with: python scripts/compare_experiments.py
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rich.console import Console
from rich.table import Table

console = Console()

# ── Ground truth for labeled query evaluation ──────────────────────────────────
# Format: (query, expected_frame_ids)
LABELED_QUERIES = [
    ("blue ford f150 truck", [12, 13, 14, 15, 22, 23, 24]),
    ("person at main gate night", [34, 35, 36, 37, 38, 39]),
    ("person in restricted area", [19, 20]),
    ("UPS delivery truck", [7, 8, 9]),
]


def _precision_at_k(results: list[dict], expected_ids: set[int], k: int = 5) -> float:
    top_k_ids = {r.get("frame_id") for r in results[:k]}
    hits = top_k_ids & expected_ids
    return len(hits) / k if k > 0 else 0.0


def exp1_extraction_accuracy() -> dict:
    """
    Experiment 1: Rule-based extraction accuracy on labeled ground truth.
    (LLM comparison requires API key; labeled as 'mocked' if unavailable.)
    """
    console.print("\n[bold]Experiment 1: Extraction Accuracy[/bold]")
    from drone_agent.simulator import load_scenario
    from drone_agent.pipeline import Pipeline

    scenario_path = Path(__file__).parent.parent / "data" / "scenarios" / "day_scenario.json"
    scenario = load_scenario(scenario_path)

    # Ground truth: frame_id -> expected object types
    ground_truth = {
        12: ["truck"],
        13: ["truck"],
        22: ["truck"],
        34: ["person"],
        35: ["person"],
        7: ["van"],
        19: ["person"],
    }

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = Path(tmp.name)

    pipeline = Pipeline("rule", use_semantic=False, db_path=db_path)
    result = pipeline.run(scenario.frames)

    correct = 0
    total = len(ground_truth)
    for frame in result.frames:
        if frame.frame_id in ground_truth:
            expected = set(ground_truth[frame.frame_id])
            detected = {obj.type.value for obj in frame.objects}
            # partial credit: at least one type matches
            if expected & detected:
                correct += 1

    accuracy = correct / total if total > 0 else 0
    console.print(f"  Rule-based accuracy: {accuracy:.1%} ({correct}/{total} frames correct)")
    console.print(f"  [dim]LLM comparison: requires API key (not available in offline mode)[/dim]")

    pipeline.close()
    try:
        db_path.unlink()
    except Exception:
        pass

    return {"rule_accuracy": round(accuracy, 3), "llm_accuracy": "N/A (no API key)"}


def exp2_search_precision() -> dict:
    """
    Experiment 2: Keyword vs semantic search precision@5 on labeled queries.
    """
    console.print("\n[bold]Experiment 2: Search Precision@5[/bold]")
    from drone_agent.simulator import load_scenario
    from drone_agent.pipeline import Pipeline

    scenario_path = Path(__file__).parent.parent / "data" / "scenarios" / "day_scenario.json"
    scenario = load_scenario(scenario_path)

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = Path(tmp.name)

    pipeline = Pipeline("rule", use_semantic=True, db_path=db_path)
    result = pipeline.run(scenario.frames)

    keyword_p5 = []
    semantic_p5 = []

    for query, expected_ids in LABELED_QUERIES:
        exp_set = set(expected_ids)

        # Keyword: simple object type query
        kw_results = result.searcher.query_by_object()
        kw_desc_results = [
            {"frame_id": f.frame_id, "description": f.description}
            for f in result.agent_state.frames
            if any(w in f.description.lower() for w in query.lower().split()[:3])
        ]
        kp = _precision_at_k(kw_desc_results, exp_set, k=5)
        keyword_p5.append(kp)

        # Semantic
        sem_results = result.searcher.semantic_search(query, top_k=5)
        sp = _precision_at_k(sem_results, exp_set, k=5)
        semantic_p5.append(sp)

        console.print(
            f"  Query: '{query[:40]}' | Keyword P@5={kp:.2f} | Semantic P@5={sp:.2f}"
        )

    avg_kw = sum(keyword_p5) / len(keyword_p5) if keyword_p5 else 0
    avg_sem = sum(semantic_p5) / len(semantic_p5) if semantic_p5 else 0

    pipeline.close()
    try:
        db_path.unlink()
    except Exception:
        pass

    return {
        "keyword_avg_p5": round(avg_kw, 3),
        "semantic_avg_p5": round(avg_sem, 3),
    }


def exp3_alert_dedup() -> dict:
    """
    Experiment 3: Alert dedup/cooldown on vs off.
    """
    console.print("\n[bold]Experiment 3: Alert Dedup (cooldown on vs mocked off)[/bold]")
    from drone_agent.simulator import load_scenario
    from drone_agent.pipeline import Pipeline

    scenario_path = Path(__file__).parent.parent / "data" / "scenarios" / "day_scenario.json"
    scenario = load_scenario(scenario_path)

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = Path(tmp.name)

    # With cooldown (normal)
    pipeline = Pipeline("rule", use_semantic=False, db_path=db_path)
    result = pipeline.run(scenario.frames)
    with_dedup = len(result.alerts)

    pipeline.close()
    try:
        db_path.unlink()
    except Exception:
        pass

    # Without dedup: estimate by counting frames that would trigger alerts
    would_trigger = sum(
        1 for f in result.frames
        for obj in f.objects
        if (obj.type.value == "person" and f.is_night)
    )

    console.print(f"  With dedup (cooldown): {with_dedup} alerts")
    console.print(f"  Without dedup (estimated): {would_trigger} alerts would fire for night-person alone")
    console.print(f"  Noise reduction: {max(0, would_trigger - with_dedup)} fewer alerts")

    return {
        "alerts_with_dedup": with_dedup,
        "alerts_without_dedup_estimate": would_trigger,
    }


def exp4_throughput() -> dict:
    """
    Experiment 4: Throughput vs frame count.
    """
    console.print("\n[bold]Experiment 4: Throughput Scaling[/bold]")
    from drone_agent.simulator import generate_synthetic_scenario
    from drone_agent.pipeline import Pipeline

    sizes = [500, 1000, 5000]
    rows = []
    for n in sizes:
        scenario = generate_synthetic_scenario(num_frames=n, seed=42)
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            db_path = Path(tmp.name)
        pipeline = Pipeline("rule", use_semantic=False, db_path=db_path)
        t0 = time.perf_counter()
        result = pipeline.run(scenario.frames)
        fps = n / (time.perf_counter() - t0)
        rows.append({"frames": n, "fps": round(fps, 1)})
        console.print(f"  {n:,} frames → {fps:.1f} fps")
        pipeline.close()
        try:
            db_path.unlink()
        except Exception:
            pass
    return {"throughput": rows}


def save_report(results: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Experiment Comparison Results\n",
        "## Experiment 1: Extraction Accuracy",
        f"- Rule-based: {results['exp1'].get('rule_accuracy', 'N/A')}",
        f"- LLM: {results['exp1'].get('llm_accuracy', 'N/A')}",
        "",
        "## Experiment 2: Search Precision@5",
        f"- Keyword avg P@5: {results['exp2'].get('keyword_avg_p5', 'N/A')}",
        f"- Semantic avg P@5: {results['exp2'].get('semantic_avg_p5', 'N/A')}",
        "",
        "## Experiment 3: Alert Dedup",
        f"- With dedup: {results['exp3'].get('alerts_with_dedup', 'N/A')} alerts",
        f"- Without dedup (est.): {results['exp3'].get('alerts_without_dedup_estimate', 'N/A')}",
        "",
        "## Experiment 4: Throughput",
        "| Frames | FPS |",
        "|--------|-----|",
    ]
    for row in results.get("exp4", {}).get("throughput", []):
        lines.append(f"| {row['frames']:,} | {row['fps']} |")

    output.write_text("\n".join(lines), encoding="utf-8")
    console.print(f"\n[green]✓[/green] Experiment results saved to {output}")


def main() -> None:
    console.rule("[bold blue]Drone Agent — Experiment Comparison")
    results = {
        "exp1": exp1_extraction_accuracy(),
        "exp2": exp2_search_precision(),
        "exp3": exp3_alert_dedup(),
        "exp4": exp4_throughput(),
    }

    output = Path(__file__).parent.parent / "docs" / "results" / "experiments.md"
    save_report(results, output)
    console.print("\n[bold green]All experiments complete.[/bold green]")


if __name__ == "__main__":
    main()
