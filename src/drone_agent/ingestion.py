"""
Ingestion layer: merges raw frames + telemetry into validated FrameRecords.
Handles malformed input, out-of-order timestamps, duplicate frame IDs.
"""
from __future__ import annotations

import logging
from typing import Iterable

from drone_agent.models import FrameRecord, RawFrame

logger = logging.getLogger(__name__)


class IngestionError(Exception):
    """Raised when a frame cannot be ingested at all."""


def _parse_hhmm(ts: str) -> tuple[int, int]:
    """Parse 'HH:MM' and return (hour, minute). Returns (0,0) on failure."""
    try:
        parts = ts.strip().split(":")
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return 0, 0


def _minutes_since_midnight(ts: str) -> int:
    h, m = _parse_hhmm(ts)
    return h * 60 + m


class Ingestion:
    """
    Ingests RawFrame objects, validates and normalizes them into FrameRecord.

    Features
    --------
    - Deduplication by frame_id (last-write wins with a warning)
    - Out-of-order detection (logs warning, still processed)
    - Malformed timestamp fallback
    - Empty description handling
    - Missing zone defaults to 'unknown'
    """

    def __init__(self) -> None:
        self._seen_ids: set[int] = set()
        self._last_time_minutes: int = -1
        self._out_of_order_count: int = 0
        self._duplicate_count: int = 0
        self._error_count: int = 0

    def ingest(self, raw: RawFrame) -> FrameRecord | None:
        """
        Convert a RawFrame to a FrameRecord with validation.

        Returns None if the frame is unrecoverable (should not normally occur).
        """
        # ── Duplicate ID detection ──────────────────────────────────────────
        if raw.frame_id in self._seen_ids:
            self._duplicate_count += 1
            logger.warning(
                "Duplicate frame_id=%d; last-write wins.", raw.frame_id
            )
        self._seen_ids.add(raw.frame_id)

        # ── Timestamp validation ────────────────────────────────────────────
        ts = (raw.timestamp or "").strip()
        if not ts:
            ts = "00:00"
            logger.warning("Frame %d: missing timestamp, defaulting to 00:00", raw.frame_id)

        h, m = _parse_hhmm(ts)
        if not (0 <= h <= 23 and 0 <= m <= 59):
            logger.warning(
                "Frame %d: malformed timestamp '%s', defaulting to 00:00", raw.frame_id, ts
            )
            ts = "00:00"
            h, m = 0, 0
        normalized_ts = f"{h:02d}:{m:02d}"

        # ── Out-of-order detection ──────────────────────────────────────────
        current_minutes = h * 60 + m
        if self._last_time_minutes >= 0 and current_minutes < self._last_time_minutes - 2:
            self._out_of_order_count += 1
            logger.warning(
                "Frame %d: out-of-order timestamp '%s' after '%02d:%02d'",
                raw.frame_id, normalized_ts,
                self._last_time_minutes // 60,
                self._last_time_minutes % 60,
            )
        self._last_time_minutes = current_minutes

        # ── Zone normalization ──────────────────────────────────────────────
        zone = (raw.zone or "unknown").strip().lower().replace(" ", "_")
        if not zone:
            zone = "unknown"

        # ── Description normalization ───────────────────────────────────────
        description = (raw.description or "").strip()
        if not description:
            logger.debug("Frame %d: empty description.", raw.frame_id)

        # ── Build FrameRecord ───────────────────────────────────────────────
        try:
            record = FrameRecord(
                frame_id=raw.frame_id,
                timestamp=normalized_ts,
                zone=zone,
                altitude_m=raw.altitude_m if raw.altitude_m is not None else 30.0,
                position_x=raw.position_x,
                position_y=raw.position_y,
                battery_pct=raw.battery_pct,
                description=description,
                objects=[],  # filled by analyzer later
                image_path=raw.image_path,
            )
        except Exception as exc:
            self._error_count += 1
            logger.error("Frame %d: validation error: %s", raw.frame_id, exc)
            return None

        return record

    def ingest_all(self, frames: Iterable[RawFrame]) -> list[FrameRecord]:
        """Ingest a sequence of RawFrames and return validated FrameRecords."""
        results: list[FrameRecord] = []
        for raw in frames:
            record = self.ingest(raw)
            if record is not None:
                results.append(record)
        logger.info(
            "Ingestion complete: %d records, %d duplicates, %d out-of-order, %d errors",
            len(results), self._duplicate_count, self._out_of_order_count, self._error_count,
        )
        return results

    @property
    def stats(self) -> dict[str, int]:
        return {
            "total_seen": len(self._seen_ids),
            "duplicates": self._duplicate_count,
            "out_of_order": self._out_of_order_count,
            "errors": self._error_count,
        }
