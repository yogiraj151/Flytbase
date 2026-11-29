"""
Vercel Serverless FastAPI entrypoint for Drone Security Analyst Agent.
Serves both the interactive web dashboard (/) and REST API (/api/*).
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

# Ensure writable output directory on Vercel serverless (/tmp)
if not os.getenv("OUTPUT_DIR"):
    os.environ["OUTPUT_DIR"] = str(Path(tempfile.gettempdir()) / "drone_outputs")

from drone_agent.agent import get_agent
from drone_agent.pipeline import Pipeline
from drone_agent.simulator import generate_synthetic_scenario, load_scenario

app = FastAPI(title="Drone Security Analyst Agent", version="0.1.0")

_SCENARIO_FILES = {
    "day_scenario": _ROOT / "data" / "scenarios" / "day_scenario.json",
    "night_intrusion": _ROOT / "data" / "scenarios" / "night_intrusion.json",
    "edge_cases": _ROOT / "data" / "scenarios" / "edge_cases.json",
}


class RunRequest(BaseModel):
    scenario: str = "day_scenario"
    use_semantic: bool = True


class SearchRequest(BaseModel):
    scenario: str = "day_scenario"
    mode: str = "semantic"  # semantic | object | time | hybrid
    query: str = ""
    obj_type: Optional[str] = None
    zone: Optional[str] = None
    from_time: str = "00:00"
    to_time: str = "23:59"
    top_k: int = 8


class ChatRequest(BaseModel):
    scenario: str = "day_scenario"
    message: str


def _execute_scenario(
    scenario_key: str,
    use_semantic: bool = True,
    prefer_sbert: bool = False,
):
    if scenario_key == "synthetic_500":
        scenario = generate_synthetic_scenario(num_frames=500, seed=42, inject_events=True)
    elif scenario_key in _SCENARIO_FILES:
        scenario = load_scenario(_SCENARIO_FILES[scenario_key])
    else:
        raise HTTPException(status_code=404, detail=f"Unknown scenario: {scenario_key}")

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = Path(tmp.name)

    pipeline = Pipeline(
        analyzer_mode="rule",
        use_semantic=use_semantic,
        db_path=db_path,
        prefer_sbert=prefer_sbert,
    )
    result = pipeline.run(scenario.frames)
    return scenario, result, pipeline, db_path


def _cleanup(pipeline: Pipeline, db_path: Path) -> None:
    pipeline.close()
    try:
        db_path.unlink()
    except OSError:
        pass


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = _ROOT / "public" / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Drone Security Analyst Agent API</h1><p>UI file missing.</p>")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "drone-security-agent"}


@app.post("/api/run")
def run_pipeline(req: RunRequest):
    scenario, result, pipeline, db_path = _execute_scenario(req.scenario, req.use_semantic)
    try:
        summary_data = result.summarizer.full_summary()
        return {
            "scenario_name": scenario.name,
            "description": scenario.description,
            "stats": result.stats,
            "summary": summary_data["summary"],
            "timeline": summary_data["timeline"],
            "events": [
                {
                    "frame_id": e.frame_id,
                    "timestamp": e.timestamp,
                    "zone": e.zone,
                    "log_message": e.log_message,
                }
                for e in result.events
            ],
            "alerts": [
                {
                    "alert_id": a.alert_id,
                    "rule_id": a.rule_id,
                    "severity": a.severity.value,
                    "timestamp": a.timestamp,
                    "zone": a.zone,
                    "message": a.message,
                    "recommendation": a.recommendation,
                }
                for a in result.alerts
            ],
            "tracks": [
                {
                    "track_id": t.track_id,
                    "name": t.display_name,
                    "type": t.object_type.value,
                    "visit_count": t.visit_count,
                    "first_seen": t.first_seen,
                    "last_seen": t.last_seen,
                    "zones": list(dict.fromkeys(t.zone_history)),
                }
                for t in result.agent_state.tracks.values()
            ],
        }
    finally:
        _cleanup(pipeline, db_path)


@app.post("/api/search")
def search_frames(req: SearchRequest):
    _, result, pipeline, db_path = _execute_scenario(
        req.scenario, use_semantic=True, prefer_sbert=False
    )
    try:
        if req.mode == "semantic":
            hits = result.searcher.semantic_search(req.query or "suspicious", top_k=req.top_k)
        elif req.mode == "object":
            hits = result.searcher.query_by_object(
                obj_type=req.obj_type or None,
                zone=req.zone or None,
            )
        elif req.mode == "time":
            hits = result.searcher.query_by_time(req.from_time, req.to_time)
        else:
            hits = result.searcher.hybrid_search(
                req.query or "truck",
                obj_type=req.obj_type or None,
                zone=req.zone or None,
                top_k=req.top_k,
            )
        return {"results": hits[:50]}
    finally:
        _cleanup(pipeline, db_path)


@app.post("/api/chat")
def chat_agent(req: ChatRequest):
    _, result, pipeline, db_path = _execute_scenario(
        req.scenario, use_semantic=True, prefer_sbert=False
    )
    try:
        agent = get_agent("router")
        agent.set_state(result.agent_state)
        reply = agent.chat(req.message)
        return {"reply": reply}
    finally:
        _cleanup(pipeline, db_path)
