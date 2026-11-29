"""
CLI entry point for the Drone Security Analyst Agent.
Run with: python -m drone_agent.cli <command>
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich import print as rprint

app = typer.Typer(
    name="drone-agent",
    help="Drone Security Analyst Agent — CLI",
    add_completion=False,
)
console = Console()

# Global state: populated after a 'run' command
_pipeline_result = None
_agent = None


def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@app.command("run")
def cmd_run(
    scenario: str = typer.Option(..., "--scenario", "-s", help="Path to scenario JSON file"),
    analyzer: str = typer.Option("rule", "--analyzer", "-a", help="Analyzer mode: rule|llm"),
    semantic: str = typer.Option("on", "--semantic", help="Semantic index: on|off"),
    db: Optional[str] = typer.Option(None, "--db", help="SQLite DB path (default: outputs/drone_agent.db)"),
) -> None:
    """Run the pipeline on a scenario file."""
    global _pipeline_result, _agent
    _setup_logging()

    from drone_agent.pipeline import Pipeline
    from drone_agent.simulator import load_scenario
    from drone_agent.agent import get_agent

    console.rule("[bold blue]Drone Security Analyst Agent")
    console.print(f"[bold]Scenario:[/bold] {scenario}")
    console.print(f"[bold]Analyzer:[/bold] {analyzer}  |  [bold]Semantic:[/bold] {semantic}")

    try:
        scenario_data = load_scenario(scenario)
    except FileNotFoundError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    db_path = Path(db) if db else None
    pipeline = Pipeline(
        analyzer_mode=analyzer,
        use_semantic=(semantic.lower() == "on"),
        db_path=db_path,
    )

    with console.status("[bold green]Processing frames..."):
        result = pipeline.run(scenario_data.frames)

    _pipeline_result = result

    # Print stats
    stats = result.stats
    console.print(f"\n[bold green]✓ Pipeline complete[/bold green]")
    console.print(f"  Frames: {stats['total_frames']}  |  Events: {stats['total_events']}  "
                  f"|  Alerts: {stats['total_alerts']}  |  "
                  f"Speed: {stats['fps']} fps")

    # Print events
    if result.events:
        console.rule("[bold]Event Log")
        for ev in result.events[:20]:
            console.print(f"  [dim]{ev.timestamp}[/dim] {ev.log_message}")
        if len(result.events) > 20:
            console.print(f"  ... and {len(result.events) - 20} more events.")

    # Print alerts
    if result.alerts:
        console.rule("[bold red]Alerts")
        severity_colors = {"HIGH": "red", "SAFETY": "bright_red", "MEDIUM": "yellow",
                           "LOW": "cyan", "INFO": "blue"}
        for al in result.alerts:
            color = severity_colors.get(al.severity.value, "white")
            console.print(f"  [[{color}]{al.severity.value}[/{color}]] {al.message}")
            console.print(f"    [dim]→ {al.recommendation}[/dim]")
    else:
        console.print("[green]No security alerts.[/green]")

    # Setup agent
    agent = get_agent()
    agent.set_state(result.agent_state)
    _agent = agent

    pipeline.close()


@app.command("query")
def cmd_query(
    obj: Optional[str] = typer.Option(None, "--object", "-o", help="Filter by object type"),
    color: Optional[str] = typer.Option(None, "--color", "-c", help="Filter by color"),
    make_model: Optional[str] = typer.Option(None, "--make", "-m", help="Filter by make/model"),
    from_time: Optional[str] = typer.Option(None, "--from", "-f", help="From time HH:MM"),
    to_time: Optional[str] = typer.Option(None, "--to", "-t", help="To time HH:MM"),
    db: Optional[str] = typer.Option(None, "--db", help="DB path"),
) -> None:
    """Query events from the database."""
    _setup_logging("WARNING")
    from drone_agent.storage import Storage
    from drone_agent.indexer import Indexer
    from drone_agent.search import Searcher
    from drone_agent.config import get_config

    cfg = get_config()
    storage = Storage(Path(db) if db else cfg.db_path)
    searcher = Searcher(storage, Indexer(use_semantic=False))

    table = Table(title="Query Results", show_header=True, header_style="bold cyan")
    table.add_column("Frame", style="dim", width=8)
    table.add_column("Time", width=8)
    table.add_column("Zone", width=15)
    table.add_column("Object", width=20)
    table.add_column("Activity", width=12)

    if from_time or to_time:
        rows = searcher.query_by_time(from_time or "00:00", to_time or "23:59")
        for row in rows[:50]:
            table.add_row(str(row.get("frame_id","")), row.get("timestamp",""), row.get("zone",""), "", "")
    else:
        rows = searcher.query_by_object(obj, color, make_model)
        for row in rows[:50]:
            table.add_row(
                str(row.get("frame_id","")),
                row.get("timestamp",""),
                row.get("zone",""),
                f"{row.get('color','')} {row.get('make_model','') or row.get('type','')}".strip(),
                row.get("activity",""),
            )

    console.print(table)
    if not rows:
        console.print("[yellow]No results found.[/yellow]")
    storage.close()


@app.command("search")
def cmd_search(
    query: str = typer.Argument(..., help="Semantic search query"),
    top_k: int = typer.Option(5, "--top", "-k", help="Number of results"),
    hybrid: bool = typer.Option(False, "--hybrid", "-H", help="Use hybrid search"),
    db: Optional[str] = typer.Option(None, "--db"),
) -> None:
    """Semantic search over frame descriptions."""
    _setup_logging("WARNING")
    from drone_agent.storage import Storage
    from drone_agent.indexer import Indexer
    from drone_agent.search import Searcher
    from drone_agent.config import get_config

    cfg = get_config()
    storage = Storage(Path(db) if db else cfg.db_path)

    # Load frames from DB for indexing
    rows = storage.conn.execute("SELECT * FROM frames").fetchall()
    from drone_agent.models import FrameRecord
    frames = [FrameRecord(frame_id=r["frame_id"], timestamp=r["timestamp"],
                          zone=r["zone"], altitude_m=r["altitude_m"] or 30.0,
                          description=r["description"] or "") for r in rows]

    indexer = Indexer(use_semantic=True)
    if frames:
        with console.status("Building semantic index..."):
            indexer.build(frames)

    searcher = Searcher(storage, indexer)

    if hybrid:
        results = searcher.hybrid_search(query, top_k=top_k)
    else:
        results = searcher.semantic_search(query, top_k=top_k)

    table = Table(title=f"Search: '{query}'", show_header=True, header_style="bold cyan")
    table.add_column("Score", width=8)
    table.add_column("Frame", width=8)
    table.add_column("Time", width=8)
    table.add_column("Zone", width=15)
    table.add_column("Description")

    for r in results:
        table.add_row(
            f"{r.get('score', 0):.3f}",
            str(r.get("frame_id", "")),
            r.get("timestamp", ""),
            r.get("zone", ""),
            r.get("description", "")[:60],
        )
    console.print(table)
    if not results:
        console.print("[yellow]No results.[/yellow]")
    storage.close()


@app.command("alerts")
def cmd_alerts(
    severity: Optional[str] = typer.Option(None, "--severity", "-s", help="HIGH|MEDIUM|LOW|INFO|SAFETY"),
    db: Optional[str] = typer.Option(None, "--db"),
) -> None:
    """Show alerts from the database."""
    _setup_logging("WARNING")
    from drone_agent.storage import Storage
    from drone_agent.config import get_config

    cfg = get_config()
    storage = Storage(Path(db) if db else cfg.db_path)

    if severity:
        rows = storage.query_alerts_by_severity(severity.upper())
    else:
        rows = storage.query_all_alerts()

    severity_colors = {"HIGH": "red", "SAFETY": "bright_red", "MEDIUM": "yellow",
                       "LOW": "cyan", "INFO": "blue"}
    for row in rows:
        sev = row["severity"]
        color = severity_colors.get(sev, "white")
        rprint(f"[[{color}]{sev}[/{color}]] {row['message']}")
        rprint(f"  [dim]Zone: {row['zone']}  |  Time: {row['timestamp']}[/dim]")
        rprint(f"  [italic]{row['recommendation']}[/italic]")
        rprint()

    if not rows:
        console.print("[green]No alerts found.[/green]")
    storage.close()


@app.command("summarize")
def cmd_summarize(
    db: Optional[str] = typer.Option(None, "--db"),
) -> None:
    """Print a summary of the last pipeline run."""
    _setup_logging("WARNING")
    from drone_agent.storage import Storage
    from drone_agent.config import get_config
    from drone_agent.models import FrameRecord, Alert, Event, Severity
    from drone_agent.summarizer import Summarizer

    cfg = get_config()
    storage = Storage(Path(db) if db else cfg.db_path)

    frame_rows = storage.conn.execute("SELECT * FROM frames").fetchall()
    frames = [FrameRecord(frame_id=r["frame_id"], timestamp=r["timestamp"],
                          zone=r["zone"], altitude_m=r["altitude_m"] or 30.0,
                          description=r["description"] or "") for r in frame_rows]

    alert_rows = storage.query_all_alerts()
    alerts = [Alert(alert_id=r["alert_id"], rule_id=r["rule_id"],
                    severity=Severity(r["severity"]), timestamp=r["timestamp"],
                    zone=r["zone"], message=r["message"],
                    recommendation=r["recommendation"] or "") for r in alert_rows]

    summ = Summarizer(frames=frames, events=[], alerts=alerts, tracks={})
    full = summ.full_summary()

    console.rule("[bold]Video Summary")
    console.print(f"\n[bold cyan]{full['summary']}[/bold cyan]\n")

    stats = full["stats"]
    console.print(
        f"Frames: {stats['frames']}  |  Events: {stats['events']}  |  "
        f"Alerts: {stats['alerts']}  |  High/Safety: {stats['high_alerts']}  |  "
        f"Unique objects: {stats['unique_objects']}"
    )

    if full["timeline"]:
        console.rule("[bold]Timeline")
        for entry in full["timeline"]:
            console.print(f"  {entry}")

    storage.close()


@app.command("chat")
def cmd_chat(
    db: Optional[str] = typer.Option(None, "--db"),
) -> None:
    """Interactive chat with the agent."""
    _setup_logging("WARNING")
    from drone_agent.storage import Storage
    from drone_agent.indexer import Indexer
    from drone_agent.search import Searcher
    from drone_agent.agent import get_agent
    from drone_agent.agent.tools import AgentState
    from drone_agent.config import get_config
    from drone_agent.models import FrameRecord, Alert, Event, Severity

    cfg = get_config()
    storage = Storage(Path(db) if db else cfg.db_path)

    # Reconstruct state from DB
    frame_rows = storage.conn.execute("SELECT * FROM frames").fetchall()
    frames = [FrameRecord(frame_id=r["frame_id"], timestamp=r["timestamp"],
                          zone=r["zone"], altitude_m=r["altitude_m"] or 30.0,
                          description=r["description"] or "") for r in frame_rows]

    alert_rows = storage.query_all_alerts()
    alerts = [Alert(alert_id=r["alert_id"], rule_id=r["rule_id"],
                    severity=Severity(r["severity"]), timestamp=r["timestamp"],
                    zone=r["zone"], message=r["message"],
                    recommendation=r["recommendation"] or "") for r in alert_rows]

    indexer = Indexer(use_semantic=True)
    with console.status("Building index for chat..."):
        indexer.build(frames)

    searcher = Searcher(storage, indexer)

    state = AgentState()
    state.frames = frames
    state.events = []
    state.alerts = alerts
    state.tracks = {}
    state.searcher = searcher

    agent = get_agent()
    agent.set_state(state)

    console.rule("[bold blue]Drone Security Agent — Chat Mode")
    console.print("Type your question (or 'quit' / 'exit' to leave, 'clear' to reset history).")
    console.print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            break
        if user_input.lower() == "clear":
            agent.reset_history()
            console.print("[dim]History cleared.[/dim]")
            continue
        if not user_input:
            continue

        response = agent.chat(user_input)
        console.print(f"\n[bold cyan]Agent:[/bold cyan] {response}\n")

    storage.close()


@app.command("generate")
def cmd_generate(
    frames: int = typer.Option(1000, "--frames", "-n", help="Number of frames to generate"),
    seed: int = typer.Option(42, "--seed", "-s", help="Random seed"),
    output: str = typer.Option("data/generated/synthetic.json", "--output", "-o"),
) -> None:
    """Generate a synthetic scenario and save to JSON."""
    _setup_logging("WARNING")
    from drone_agent.simulator import generate_synthetic_scenario

    console.print(f"Generating synthetic scenario: {frames} frames (seed={seed})...")
    scenario = generate_synthetic_scenario(num_frames=frames, seed=seed)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(scenario.model_dump(), f, indent=2)
    console.print(f"[green]✓[/green] Saved to {output_path}")


@app.command("benchmark")
def cmd_benchmark(
    sizes: str = typer.Option("1000,5000,10000", "--sizes", help="Comma-separated frame counts"),
    seed: int = typer.Option(42, "--seed"),
    output: str = typer.Option("docs/results/benchmark.md", "--output"),
) -> None:
    """Run throughput and latency benchmark."""
    _setup_logging("WARNING")
    from drone_agent.simulator import generate_synthetic_scenario
    from drone_agent.pipeline import Pipeline
    import time

    frame_sizes = [int(s.strip()) for s in sizes.split(",")]
    results = []

    for n in frame_sizes:
        console.print(f"Benchmarking {n} frames...")
        scenario = generate_synthetic_scenario(num_frames=n, seed=seed)

        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            db_path = Path(tmp.name)

        pipeline = Pipeline(analyzer_mode="rule", use_semantic=True, db_path=db_path)
        t0 = time.perf_counter()
        result = pipeline.run(scenario.frames)
        t1 = time.perf_counter()
        elapsed = t1 - t0
        fps = n / elapsed

        # Query latency
        t_q0 = time.perf_counter()
        for _ in range(10):
            result.searcher.query_by_object("truck")
        t_q1 = time.perf_counter()
        query_ms = (t_q1 - t_q0) / 10 * 1000

        t_s0 = time.perf_counter()
        for _ in range(5):
            result.searcher.semantic_search("suspicious person at gate")
        t_s1 = time.perf_counter()
        semantic_ms = (t_s1 - t_s0) / 5 * 1000

        results.append({
            "frames": n,
            "elapsed_s": round(elapsed, 2),
            "fps": round(fps, 1),
            "events": result.stats["total_events"],
            "alerts": result.stats["total_alerts"],
            "structured_query_ms": round(query_ms, 1),
            "semantic_query_ms": round(semantic_ms, 1),
        })

        pipeline.close()
        try:
            db_path.unlink()
        except Exception:
            pass

        console.print(f"  → {fps:.1f} fps | struct query: {query_ms:.1f}ms | semantic: {semantic_ms:.1f}ms")

    # Write markdown report
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Benchmark Results\n",
        "| Frames | Elapsed (s) | FPS | Events | Alerts | Struct Query (ms) | Semantic Query (ms) |",
        "|--------|-------------|-----|--------|--------|-------------------|---------------------|",
    ]
    for r in results:
        lines.append(
            f"| {r['frames']} | {r['elapsed_s']} | {r['fps']} | {r['events']} | "
            f"{r['alerts']} | {r['structured_query_ms']} | {r['semantic_query_ms']} |"
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")
    console.print(f"\n[green]✓[/green] Benchmark saved to {output_path}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
