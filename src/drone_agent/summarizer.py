"""
Summarizer: generates 1-sentence summary, timeline, and chunk summaries.
LLM-based when available; template-based offline.
"""
from __future__ import annotations

import logging
from typing import Optional

from drone_agent.models import Alert, Event, FrameRecord, Track

logger = logging.getLogger(__name__)


class Summarizer:
    """
    Video monitoring session summarizer.
    Generates a 1-sentence summary, timeline, and hierarchical chunk summaries.
    """

    def __init__(
        self,
        frames: list[FrameRecord],
        events: list[Event],
        alerts: list[Alert],
        tracks: dict[str, Track],
        chunk_summaries: Optional[list[str]] = None,
    ) -> None:
        self._frames = frames
        self._events = events
        self._alerts = alerts
        self._tracks = tracks
        self._chunk_summaries = chunk_summaries or []

    def one_sentence_summary(self) -> str:
        """Return a single sentence describing the monitoring session."""
        n_frames = len(self._frames)
        n_events = len(self._events)
        high = [a for a in self._alerts if a.severity.value in ("HIGH", "SAFETY")]
        n_tracks = len(self._tracks)
        unique_zones = {f.zone for f in self._frames if f.zone != "unknown"}

        if not self._alerts:
            return (
                f"The drone monitored {len(unique_zones)} zone(s) across {n_frames} frames, "
                f"detected {n_events} events with no security alerts."
            )
        return (
            f"The drone monitored property across {n_frames} frames, detecting {n_events} events "
            f"with {len(self._alerts)} alerts ({len(high)} high/safety priority) involving "
            f"{n_tracks} unique objects across zones: {', '.join(sorted(unique_zones))}."
        )

    def build_timeline(self, max_entries: int = 20) -> list[str]:
        """Build a chronological timeline of key events and alerts."""
        entries: list[tuple[str, str]] = []

        for alert in self._alerts:
            prefix = f"[{alert.severity.value}]"
            entries.append((alert.timestamp, f"{prefix} {alert.message}"))

        for event in self._events:
            if event.log_message:
                entries.append((event.timestamp, f"EVENT: {event.log_message}"))

        # Sort by timestamp string (HH:MM, lexicographic works for same-day)
        entries.sort(key=lambda x: x[0])
        return [f"{ts}: {msg}" for ts, msg in entries[:max_entries]]

    def full_summary(self) -> dict:
        """Return full summary dict with one_sentence, timeline, stats, chunks."""
        return {
            "summary": self.one_sentence_summary(),
            "timeline": self.build_timeline(),
            "stats": {
                "frames": len(self._frames),
                "events": len(self._events),
                "alerts": len(self._alerts),
                "high_alerts": len([a for a in self._alerts if a.severity.value in ("HIGH", "SAFETY")]),
                "unique_objects": len(self._tracks),
                "zones": list({f.zone for f in self._frames if f.zone != "unknown"}),
            },
            "chunk_summaries": self._chunk_summaries,
        }
