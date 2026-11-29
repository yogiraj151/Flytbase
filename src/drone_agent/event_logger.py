"""
Event logger: formats and writes human-readable event log lines.
Writes to console (via rich), to outputs/events.log, and SQLite.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from drone_agent.config import get_config
from drone_agent.models import DetectedObject, Event, FrameRecord, Track

logger = logging.getLogger(__name__)


def _format_object(obj: DetectedObject, track: Optional[Track] = None) -> str:
    """Format an object as 'Blue Ford F150' or 'Person in dark clothing'."""
    if track:
        return track.display_name
    return obj.display_name


def build_log_message(
    frame: FrameRecord,
    tracks: list[Track],
) -> str:
    """
    Build a human-readable log message for a frame.

    Examples:
      "Blue Ford F150 spotted at garage, 12:00."
      "Blue Ford F150 spotted at main gate, 15:00 (visit #2 today)."
      "Person in dark clothing standing at main gate, 00:01."
    """
    if not frame.objects and not tracks:
        return ""

    cfg = get_config()
    zone_name = cfg.zone_display(frame.zone)
    ts = frame.timestamp
    messages: list[str] = []

    for i, obj in enumerate(frame.objects):
        track = tracks[i] if i < len(tracks) else None
        name = _format_object(obj, track)

        activity_str = ""
        if obj.activity.value not in ("unknown", "driving", "parked"):
            activity_str = f" {obj.activity.value}"

        visit_str = ""
        if track and track.visit_count >= 2:
            visit_str = f" (visit #{track.visit_count} today)"

        msg = f"{name}{activity_str} spotted at {zone_name}, {ts}{visit_str}."
        messages.append(msg)

    return " | ".join(messages)


class EventLogger:
    """
    Logs events to:
    1. Python logger (DEBUG/INFO)
    2. outputs/events.log file
    3. In-memory event list (returned to pipeline for SQLite storage)
    """

    def __init__(self) -> None:
        self._cfg = get_config()
        self._event_counter = 0
        self._log_file: Optional[Path] = None
        self._file_handle = None
        self._open_log_file()

    def _open_log_file(self) -> None:
        log_path = self._cfg.events_log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._file_handle = open(log_path, "a", encoding="utf-8")
            self._log_file = log_path
        except OSError as e:
            logger.warning("Cannot open events log file: %s", e)

    def log_frame(
        self,
        frame: FrameRecord,
        tracks: list[Track],
    ) -> Optional[Event]:
        """
        Log a frame's events. Returns an Event object (for DB storage) or None.
        """
        msg = build_log_message(frame, tracks)
        if not msg:
            return None

        self._event_counter += 1
        event = Event(
            event_id=self._event_counter,
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            zone=frame.zone,
            description=frame.description,
            objects=frame.objects,
            track_ids=[t.track_id for t in tracks if t is not None],
            visit_counts={t.track_id: t.visit_count for t in tracks if t is not None},
            log_message=msg,
        )

        # Write to file
        line = f"[{frame.timestamp}] Frame {frame.frame_id:04d} | {msg}"
        if self._file_handle:
            try:
                self._file_handle.write(line + "\n")
                self._file_handle.flush()
            except OSError as e:
                logger.warning("Could not write to events log: %s", e)

        logger.info("EVENT: %s", msg)
        return event

    def close(self) -> None:
        if self._file_handle:
            self._file_handle.close()
            self._file_handle = None

    def __del__(self) -> None:
        self.close()
