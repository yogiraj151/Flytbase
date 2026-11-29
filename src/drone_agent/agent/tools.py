"""
Shared tool functions used by both the router agent and LLM agent.
All tools operate on a DroneAgentState injected at construction.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from drone_agent.models import Alert, Event, FrameRecord, ObjectType, Severity, Track
from drone_agent.agent.recommendations import get_recommendation

logger = logging.getLogger(__name__)


class AgentState:
    """
    Holds references to all runtime data needed by agent tools.
    Set by the pipeline after processing completes.
    """
    frames: list[FrameRecord] = []
    events: list[Event] = []
    alerts: list[Alert] = []
    tracks: dict[str, Track] = {}
    # search module handle (optional)
    searcher: Any = None
    summarizer: Any = None


# ── Tool functions ─────────────────────────────────────────────────────────────

def query_by_time(
    state: AgentState,
    from_time: str = "00:00",
    to_time: str = "23:59",
) -> list[dict]:
    """Return events within a time range."""
    def _m(ts: str) -> int:
        try:
            h, m = map(int, ts.split(":"))
            return h * 60 + m
        except ValueError:
            return 0

    lo, hi = _m(from_time), _m(to_time)

    def _in_range(ts: str) -> bool:
        m = _m(ts)
        if lo <= hi:
            return lo <= m <= hi
        # Wraps around midnight (e.g. 22:00 to 06:00)
        return m >= lo or m <= hi

    sources = state.events if state.events else state.frames
    result = [
        {
            "frame_id": item.frame_id,
            "timestamp": item.timestamp,
            "zone": item.zone,
            "message": getattr(item, "log_message", "") or item.description,
        }
        for item in sources
        if _in_range(item.timestamp)
    ]
    return result


def query_by_object(
    state: AgentState,
    obj_type: Optional[str] = None,
    color: Optional[str] = None,
    make_model: Optional[str] = None,
    zone: Optional[str] = None,
) -> list[dict]:
    """Return events matching object type/color/make_model/zone filters."""
    results = []
    # Use events if they carry objects; otherwise fall back to frames
    has_event_objects = any(e.objects for e in state.events)
    sources = state.events if has_event_objects else state.frames

    for item in sources:
        msg = getattr(item, "log_message", "") or item.description
        for obj in item.objects:
            match = True
            if obj_type and obj.type.value.lower() != obj_type.lower():
                # Also check parent categories
                if obj_type.lower() == "vehicle" and obj.type.value not in (
                    "truck", "car", "van", "vehicle", "motorcycle"
                ):
                    match = False
                elif obj_type.lower() != "vehicle":
                    match = False
            if color and (not obj.color or color.lower() not in obj.color.lower()):
                match = False
            if make_model and (not obj.make_model or make_model.lower() not in obj.make_model.lower()):
                match = False
            if zone and item.zone != zone.lower().replace(" ", "_"):
                match = False
            if match:
                results.append({
                    "frame_id": item.frame_id,
                    "timestamp": item.timestamp,
                    "zone": item.zone,
                    "object": obj.display_name,
                    "activity": obj.activity.value,
                    "message": msg,
                })
    return results


def get_alerts(
    state: AgentState,
    severity: Optional[str] = None,
    rule_id: Optional[str] = None,
    zone: Optional[str] = None,
) -> list[dict]:
    """Return alerts, optionally filtered."""
    results = []
    for alert in state.alerts:
        if severity and alert.severity.value.upper() != severity.upper():
            continue
        if rule_id and alert.rule_id.upper() != rule_id.upper():
            continue
        if zone and alert.zone != zone.lower().replace(" ", "_"):
            continue
        results.append({
            "alert_id": alert.alert_id,
            "severity": alert.severity.value,
            "rule_id": alert.rule_id,
            "timestamp": alert.timestamp,
            "zone": alert.zone,
            "message": alert.message,
            "recommendation": alert.recommendation,
        })
    return results


def get_object_history(state: AgentState, identifier: str) -> dict:
    """
    Return full history of a track by track_id or object label substring.
    E.g., 'Ford F150', 'truck', 'person_1'
    """
    # Try direct track_id match
    track = state.tracks.get(identifier)
    if not track:
        # Search by display name substring
        ident_lower = identifier.lower()
        for t in state.tracks.values():
            if (
                ident_lower in t.display_name.lower()
                or ident_lower in t.track_id.lower()
                or (t.make_model and ident_lower in t.make_model.lower())
                or (t.object_type.value in ident_lower)
            ):
                track = t
                break
    if not track:
        return {"error": f"No track found for '{identifier}'"}

    return {
        "track_id": track.track_id,
        "type": track.object_type.value,
        "name": track.display_name,
        "first_seen": track.first_seen,
        "last_seen": track.last_seen,
        "visit_count": track.visit_count,
        "zones_visited": list(set(track.zone_history)),
        "frame_count": len(track.frame_ids),
        "loitering_detected": track.loitering_alerted,
    }


def semantic_search(state: AgentState, query: str, top_k: int = 5) -> list[dict]:
    """Perform semantic search over frame descriptions."""
    if state.searcher:
        try:
            return state.searcher.semantic_search(query, top_k=top_k)
        except Exception as e:
            logger.warning("Semantic search failed: %s", e)

    # Fallback: keyword search
    q_lower = query.lower()
    results = []
    for frame in state.frames:
        if q_lower in frame.description.lower():
            results.append({
                "frame_id": frame.frame_id,
                "timestamp": frame.timestamp,
                "zone": frame.zone,
                "description": frame.description,
                "score": 1.0,
            })
    return results[:top_k]


def summarize_video(state: AgentState) -> dict:
    """Return a 1-sentence summary and event timeline."""
    if state.summarizer:
        try:
            return state.summarizer.full_summary()
        except Exception as e:
            logger.warning("Summarizer failed: %s", e)

    # Template-based fallback
    n_frames = len(state.frames)
    n_events = len(state.events)
    n_alerts = len(state.alerts)
    high_alerts = [a for a in state.alerts if a.severity.value in ("HIGH", "SAFETY")]
    n_tracks = len(state.tracks)

    summary_sentence = (
        f"Drone monitored property across {n_frames} frames, detecting {n_events} events "
        f"with {n_tracks} unique objects and issuing {n_alerts} alerts "
        f"({len(high_alerts)} high/safety priority)."
    )

    # Build timeline from alerts + key events
    timeline = []
    for alert in state.alerts[:10]:
        timeline.append(f"{alert.timestamp}: [{alert.severity.value}] {alert.message}")
    for event in state.events[:5]:
        timeline.append(f"{event.timestamp}: {event.log_message}")
    timeline.sort()

    return {
        "summary": summary_sentence,
        "timeline": timeline[:15],
        "stats": {
            "frames": n_frames,
            "events": n_events,
            "alerts": n_alerts,
            "high_alerts": len(high_alerts),
            "unique_objects": n_tracks,
        },
    }


def recommend_actions(state: AgentState, context: str = "") -> list[str]:
    """Return action recommendations based on current alert state."""
    recommendations = set()

    for alert in state.alerts:
        rec = alert.recommendation or get_recommendation(alert.rule_id, alert.zone)
        recommendations.add(rec)

    if not recommendations:
        recommendations.add("No significant security events detected. Continue routine monitoring.")

    return sorted(recommendations)
