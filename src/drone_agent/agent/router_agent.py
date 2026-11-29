"""
Offline intent-based router agent.
Maps user queries to tool calls without an LLM.
Implements the same interface as LLMAgent.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from drone_agent.agent.tools import (
    AgentState,
    get_alerts,
    get_object_history,
    query_by_object,
    query_by_time,
    recommend_actions,
    semantic_search,
    summarize_video,
)

logger = logging.getLogger(__name__)


# ── Intent patterns ────────────────────────────────────────────────────────────
_INTENT_PATTERNS = [
    # Summary
    (re.compile(r"\b(summariz|summary|overview|recap)\b", re.I), "summarize"),
    # Alerts
    (re.compile(r"\b(alerts?|alarms?|warnings?|dangers?|threats?)\b", re.I), "alerts"),
    # Recommendations
    (re.compile(r"\b(recommends?|recommendations?|actions?|what should|advise|suggest|next steps?)\b", re.I), "recommend"),
    # Time queries
    (re.compile(r"\b(between|from\s+\d|at\s+\d|during|midnight|noon|morning|night|evening)\b", re.I), "time_query"),
    # Object history
    (re.compile(r"\b(history|how many times?|visits?|enter|came back|return)\b", re.I), "object_history"),
    # Object query
    (re.compile(r"\b(trucks?|cars?|vans?|vehicles?|persons?|people|who|what objects?)\b", re.I), "object_query"),
    # Semantic
    (re.compile(r"\b(search|find|show|suspicious|unusual|near|around)\b", re.I), "semantic"),
]

# ── Entity extractors ──────────────────────────────────────────────────────────
_TIME_RE = re.compile(r"\b(\d{1,2}:\d{2})\b")
_SEVERITY_RE = re.compile(r"\b(HIGH|MEDIUM|LOW|INFO|SAFETY)\b", re.I)
_OBJ_TYPE_RE = re.compile(
    r"\b(truck|car|van|vehicle|person|people|motorcycle|bicycle|animal|package)\b", re.I
)
_COLOR_RE = re.compile(
    r"\b(red|blue|green|yellow|white|black|silver|gray|grey|brown|orange|dark)\b", re.I
)
_MAKE_MODEL_RE = re.compile(
    r"(ford\s+f[-\s]?150|toyota\s+camry|honda|chevrolet|tesla|ups|fedex|delivery\s+van)",
    re.I,
)


def _extract_times(text: str) -> list[str]:
    return _TIME_RE.findall(text)


def _extract_severity(text: str) -> str | None:
    m = _SEVERITY_RE.search(text)
    return m.group(0).upper() if m else None


def _extract_obj_type(text: str) -> str | None:
    m = _OBJ_TYPE_RE.search(text)
    if m:
        t = m.group(0).lower()
        return "person" if t == "people" else t
    return None


def _extract_color(text: str) -> str | None:
    m = _COLOR_RE.search(text)
    return m.group(0).lower() if m else None


def _extract_make_model(text: str) -> str | None:
    m = _MAKE_MODEL_RE.search(text)
    return m.group(0) if m else None


def _get_intent(text: str) -> str:
    for pattern, intent in _INTENT_PATTERNS:
        if pattern.search(text):
            return intent
    return "semantic"  # default to semantic search


class RouterAgent:
    """
    Offline intent-based agent.
    Maintains conversation history for multi-turn Q&A.
    """

    def __init__(self) -> None:
        self._state: AgentState | None = None
        self._history: list[dict[str, str]] = []

    def set_state(self, state: AgentState) -> None:
        """Inject runtime state (called by pipeline after processing)."""
        self._state = state

    def _format_results(self, results: Any, intent: str) -> str:
        """Format tool results into a human-readable answer."""
        if not results:
            return "No results found for your query."

        if intent == "summarize":
            if isinstance(results, dict):
                lines = [results.get("summary", "")]
                timeline = results.get("timeline", [])
                if timeline:
                    lines.append("\nKey timeline events:")
                    for t in timeline[:8]:
                        lines.append(f"  • {t}")
                stats = results.get("stats", {})
                if stats:
                    lines.append(
                        f"\nStats: {stats.get('frames',0)} frames | "
                        f"{stats.get('events',0)} events | "
                        f"{stats.get('alerts',0)} alerts | "
                        f"{stats.get('unique_objects',0)} unique objects"
                    )
                return "\n".join(lines)

        if intent == "recommend":
            if isinstance(results, list):
                lines = ["Recommended actions:"]
                for r in results:
                    lines.append(f"  • {r}")
                return "\n".join(lines)

        if isinstance(results, list):
            if not results:
                return "No matching records found."
            lines = []
            for item in results[:10]:
                if isinstance(item, dict):
                    if "message" in item:
                        lines.append(f"  [{item.get('timestamp', '?')}] {item['message']}")
                    elif "description" in item:
                        lines.append(
                            f"  [{item.get('timestamp', '?')}] Frame {item.get('frame_id', '?')}: "
                            f"{item['description']}"
                        )
                    elif "recommendation" in item:
                        lines.append(
                            f"  [{item.get('severity', '?')}] {item.get('message', '')} "
                            f"→ {item['recommendation']}"
                        )
                    else:
                        lines.append(f"  {item}")
            if len(results) > 10:
                lines.append(f"  ... and {len(results) - 10} more.")
            return "\n".join(lines)

        if isinstance(results, dict):
            if "error" in results:
                return results["error"]
            lines = []
            for k, v in results.items():
                if isinstance(v, list):
                    lines.append(f"  {k}: {', '.join(str(x) for x in v)}")
                else:
                    lines.append(f"  {k}: {v}")
            return "\n".join(lines)

        return str(results)

    def chat(self, user_message: str) -> str:
        """Process a user message and return the agent's response."""
        if not self._state:
            return "Agent state not initialized. Run the pipeline first."

        self._history.append({"role": "user", "content": user_message})

        intent = _get_intent(user_message)
        logger.debug("RouterAgent intent: %s for '%s'", intent, user_message)

        result = None

        if intent == "summarize":
            result = summarize_video(self._state)

        elif intent == "alerts":
            severity = _extract_severity(user_message)
            result = get_alerts(self._state, severity=severity)

        elif intent == "recommend":
            result = recommend_actions(self._state)

        elif intent == "time_query":
            times = _extract_times(user_message)
            if len(times) >= 2:
                result = query_by_time(self._state, times[0], times[1])
            elif len(times) == 1:
                result = query_by_time(self._state, times[0], times[0])
            else:
                # Context clues
                if re.search(r"midnight|night", user_message, re.I):
                    result = query_by_time(self._state, "22:00", "06:00")
                elif re.search(r"noon|midday", user_message, re.I):
                    result = query_by_time(self._state, "11:30", "12:30")
                elif re.search(r"morning", user_message, re.I):
                    result = query_by_time(self._state, "06:00", "12:00")
                elif re.search(r"afternoon", user_message, re.I):
                    result = query_by_time(self._state, "12:00", "18:00")
                else:
                    result = query_by_time(self._state)

        elif intent == "object_history":
            # Try to find what object they're asking about
            make_model = _extract_make_model(user_message)
            obj_type = _extract_obj_type(user_message)
            identifier = make_model or obj_type or "truck"
            result = get_object_history(self._state, identifier)

        elif intent == "object_query":
            obj_type = _extract_obj_type(user_message)
            color = _extract_color(user_message)
            make_model = _extract_make_model(user_message)
            result = query_by_object(
                self._state,
                obj_type=obj_type,
                color=color,
                make_model=make_model,
            )

        else:  # semantic
            result = semantic_search(self._state, user_message, top_k=5)

        response = self._format_results(result, intent)
        self._history.append({"role": "assistant", "content": response})
        return response

    def reset_history(self) -> None:
        """Clear conversation history."""
        self._history.clear()

    @property
    def history(self) -> list[dict[str, str]]:
        return list(self._history)
