"""
End-to-end demo script. Run with: python scripts/run_demo.py
Demonstrates the full pipeline with logs, alerts, queries, summary, and agent Q&A.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rich.console import Console
from rich.rule import Rule
from rich.table import Table
from rich import print as rprint

console = Console()


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    console.print()
    console.print(Rule("[bold blue]🚁 Drone Security Analyst Agent — Live Demo"))
    console.print()

    # ── Load components ────────────────────────────────────────────────────────
    from drone_agent.pipeline import Pipeline
    from drone_agent.simulator import load_scenario
    from drone_agent.agent import get_agent

    scenario_path = Path(__file__).parent.parent / "data" / "scenarios" / "day_scenario.json"
    console.print(f"[bold]Loading scenario:[/bold] {scenario_path.name}")
    scenario = load_scenario(scenario_path)
    console.print(f"[dim]  {len(scenario.frames)} frames loaded[/dim]\n")

    # ── Run pipeline ───────────────────────────────────────────────────────────
    console.print(Rule("[bold green]Step 1: Processing Pipeline"))
    console.print("[dim]Running: ingest → analyze → track → log → alert → index...[/dim]\n")

    pipeline = Pipeline(analyzer_mode="rule", use_semantic=True)
    result = pipeline.run(scenario.frames)
    stats = result.stats

    console.print(f"[bold green]✓ Pipeline complete[/bold green]")
    console.print(f"  Frames processed : [cyan]{stats['total_frames']}[/cyan]")
    console.print(f"  Events logged    : [cyan]{stats['total_events']}[/cyan]")
    console.print(f"  Alerts raised    : [cyan]{stats['total_alerts']}[/cyan]")
    console.print(f"  Unique tracks    : [cyan]{stats['unique_tracks']}[/cyan]")
    console.print(f"  Speed            : [cyan]{stats['fps']} fps[/cyan]")

    # ── Event log ─────────────────────────────────────────────────────────────
    console.print()
    console.print(Rule("[bold]Step 2: Event Log"))
    console.print("[dim]Sample event log entries:[/dim]\n")
    for ev in result.events[:10]:
        console.print(f"  [dim]{ev.timestamp}[/dim]  {ev.log_message}")

    # ── Alerts ────────────────────────────────────────────────────────────────
    console.print()
    console.print(Rule("[bold red]Step 3: Security Alerts"))
    if result.alerts:
        severity_colors = {
            "HIGH": "red", "SAFETY": "bright_red",
            "MEDIUM": "yellow", "LOW": "cyan", "INFO": "blue"
        }
        for al in result.alerts:
            color = severity_colors.get(al.severity.value, "white")
            console.print(f"  [[{color}]{al.severity.value:6s}[/{color}]] {al.message}")
            console.print(f"           [dim italic]→ {al.recommendation}[/dim italic]")
            console.print()
    else:
        console.print("[green]  No alerts.[/green]")

    # ── Indexed frame queries ──────────────────────────────────────────────────
    console.print(Rule("[bold]Step 4: Frame-by-Frame Indexing & Queries"))
    console.print("[dim]Structured query: all truck events[/dim]\n")

    truck_results = result.searcher.query_by_object(obj_type="truck")
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Frame", width=8)
    table.add_column("Time", width=8)
    table.add_column("Zone", width=15)
    table.add_column("Object", width=20)
    table.add_column("Activity", width=12)
    for row in truck_results[:8]:
        table.add_row(
            str(row.get("frame_id", "")),
            row.get("timestamp", ""),
            row.get("zone", ""),
            f"{row.get('color', '') or ''} {row.get('make_model', '') or row.get('type', '')}".strip(),
            row.get("activity", ""),
        )
    console.print(table)

    console.print()
    console.print("[dim]Semantic search: 'suspicious person near entrance'[/dim]\n")
    semantic_results = result.searcher.semantic_search("suspicious person near entrance", top_k=3)
    for r in semantic_results:
        score = r.get("score", 0)
        console.print(f"  [dim]Score {score:.3f}[/dim]  [{r['timestamp']}] {r['description'][:70]}")

    console.print()
    console.print("[dim]Time range query: 00:00 - 01:00[/dim]\n")
    night_results = result.searcher.query_by_time("00:00", "01:00")
    for row in night_results[:5]:
        console.print(f"  [{row.get('timestamp', '')}] Zone: {row.get('zone', '')} | {row.get('description', '')[:60]}")

    # ── Summary ───────────────────────────────────────────────────────────────
    console.print()
    console.print(Rule("[bold]Step 5: Video Summary"))
    summary_data = result.summarizer.full_summary()
    console.print(f"\n[bold cyan]{summary_data['summary']}[/bold cyan]\n")
    console.print("[bold]Timeline (top events):[/bold]")
    for entry in summary_data["timeline"][:8]:
        console.print(f"  • {entry}")

    # ── Agent Q&A ─────────────────────────────────────────────────────────────
    console.print()
    console.print(Rule("[bold]Step 6: Agent Q&A (Follow-up Questions)"))

    agent = get_agent()
    agent.set_state(result.agent_state)

    questions = [
        "What objects were detected in the video?",
        "How many times did the truck enter today?",
        "When was a person at the main gate at night?",
        "What was the most serious alert?",
        "What actions should security take?",
        "Show me the video summary",
    ]

    for q in questions:
        console.print(f"\n[bold yellow]Q:[/bold yellow] {q}")
        answer = agent.chat(q)
        console.print(f"[bold cyan]A:[/bold cyan] {answer}")

    # ── Done ───────────────────────────────────────────────────────────────────
    console.print()
    console.print(Rule("[bold green]Demo Complete ✓"))
    console.print(
        "\n[dim]Run [bold]python -m drone_agent.cli --help[/bold] for all CLI commands.[/dim]"
    )
    pipeline.close()


if __name__ == "__main__":
    main()
