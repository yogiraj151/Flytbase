"""
Context manager: rolling per-entity state + hierarchical summarization.
Ensures the agent never receives all frames in one prompt.
"""
from __future__ import annotations

import logging
from collections import deque
from typing import Optional

from drone_agent.models import Alert, Event, FrameRecord, ObjectType, Track

logger = logging.getLogger(__name__)

CHUNK_SIZE = 50  # frames per summarization chunk


class ContextManager:
    """
    Maintains rolling context for the drone monitoring session.

    - Per-entity state (tracks) for loitering/repeat detection.
    - Chunk-level summaries for scalability (hierarchical summarization).
    - Provides context snapshots to agents without overwhelming the prompt.
    """

    def __init__(self, chunk_size: int = CHUNK_SIZE) -> None:
        self._chunk_size = chunk_size
        self._frame_buffer: deque[FrameRecord] = deque(maxlen=chunk_size * 2)
        self._chunk_summaries: list[str] = []
        self._all_events: list[Event] = []
        self._all_alerts: list[Alert] = []
        self._frame_count = 0
        self._current_chunk_frames: list[FrameRecord] = []

    def add_frame(
        self,
        frame: FrameRecord,
        events: list[Event],
        alerts: list[Alert],
    ) -> None:
        """Add a processed frame to context."""
        self._frame_buffer.append(frame)
        self._all_events.extend(events)
        self._all_alerts.extend(alerts)
        self._current_chunk_frames.append(frame)
        self._frame_count += 1

        # Create chunk summary when chunk is full
        if len(self._current_chunk_frames) >= self._chunk_size:
            summary = self._summarize_chunk(self._current_chunk_frames)
            self._chunk_summaries.append(summary)
            logger.debug("Chunk summary #%d created.", len(self._chunk_summaries))
            self._current_chunk_frames = []

    def _summarize_chunk(self, frames: list[FrameRecord]) -> str:
        """Template-based chunk summary (LLM if available)."""
        if not frames:
            return ""

        # Gather stats
        all_objects = [obj for f in frames for obj in f.objects]
        object_counts: dict[str, int] = {}
        for obj in all_objects:
            key = obj.display_name
            object_counts[key] = object_counts.get(key, 0) + 1

        alerts_in_chunk = [
            a for a in self._all_alerts
            if any(a.timestamp >= f.timestamp for f in frames)
        ]

        start_ts = frames[0].timestamp
        end_ts = frames[-1].timestamp
        zones = list({f.zone for f in frames})

        top_objects = sorted(object_counts.items(), key=lambda x: -x[1])[:3]
        obj_str = "; ".join(f"{n} ({c}x)" for n, c in top_objects) if top_objects else "No objects"

        alert_count = len(alerts_in_chunk)
        summary = (
            f"[{start_ts}-{end_ts}] {len(frames)} frames across zones: {', '.join(zones)}. "
            f"Objects detected: {obj_str}. Alerts: {alert_count}."
        )
        return summary

    def finalize(self) -> None:
        """Summarize any remaining frames in the current chunk."""
        if self._current_chunk_frames:
            summary = self._summarize_chunk(self._current_chunk_frames)
            if summary:
                self._chunk_summaries.append(summary)
            self._current_chunk_frames = []

    def get_session_summary(self) -> str:
        """Return a summary-of-summaries for the entire session."""
        if not self._chunk_summaries:
            return "No data processed yet."

        n_chunks = len(self._chunk_summaries)
        total_alerts = len(self._all_alerts)
        high_alerts = [a for a in self._all_alerts if a.severity.value in ("HIGH", "SAFETY")]

        lines = [
            f"Session overview: {self._frame_count} frames across {n_chunks} chunks.",
            f"Total alerts: {total_alerts} ({len(high_alerts)} high/safety priority).",
            "",
            "Chunk summaries:",
        ]
        for i, s in enumerate(self._chunk_summaries, 1):
            lines.append(f"  Chunk {i}: {s}")

        return "\n".join(lines)

    def get_recent_context(self, n: int = 10) -> list[FrameRecord]:
        """Return the N most recent frames."""
        recent = list(self._frame_buffer)
        return recent[-n:]

    @property
    def total_frames(self) -> int:
        return self._frame_count

    @property
    def chunk_summaries(self) -> list[str]:
        return list(self._chunk_summaries)

    @property
    def all_alerts(self) -> list[Alert]:
        return list(self._all_alerts)
