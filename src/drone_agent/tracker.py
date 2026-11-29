"""
Lightweight identity tracker: maintains persistent tracks across frames.
Detects same vehicle/person via attributes + zone + time proximity.
"""
from __future__ import annotations

import logging
import re
from typing import Optional

from drone_agent.models import DetectedObject, FrameRecord, ObjectType, Track

logger = logging.getLogger(__name__)


def _minutes(ts: str) -> int:
    try:
        h, m = map(int, ts.split(":"))
        return h * 60 + m
    except ValueError:
        return 0


def _gap_minutes(ts1: str, ts2: str) -> int:
    """Minutes between two timestamps, wrapping around midnight."""
    a, b = _minutes(ts1), _minutes(ts2)
    diff = abs(b - a)
    return min(diff, 1440 - diff)  # handle midnight wrap


class Tracker:
    """
    Lightweight identity tracker.

    Matching strategy (no ML needed):
    - For vehicles: match on (make_model OR color+type) AND zone (± 1 zone)
    - For persons: match on (attributes overlap OR same zone, same time window)
    - A new visit is counted when the same track reappears after > 10 min gap
    """

    _GAP_MINUTES = 10        # min gap to count as a new visit
    _MATCH_WINDOW = 30       # max minutes to look back for identity match

    def __init__(self) -> None:
        self._tracks: dict[str, Track] = {}  # track_id -> Track
        self._counter: dict[str, int] = {}   # type -> counter for id gen

    def _new_id(self, obj_type: ObjectType) -> str:
        key = obj_type.value
        self._counter[key] = self._counter.get(key, 0) + 1
        return f"{key}_{self._counter[key]}"

    def _signature(self, obj: DetectedObject) -> str:
        """Create a matchable signature for an object."""
        parts = [obj.type.value]
        if obj.make_model:
            parts.append(obj.make_model.lower().replace(" ", "_"))
        elif obj.color:
            parts.append(obj.color.lower())
        return "|".join(parts)

    def _find_matching_track(
        self,
        obj: DetectedObject,
        zone: str,
        timestamp: str,
    ) -> Optional[Track]:
        """Find an existing track that matches this object."""
        sig = self._signature(obj)
        for track in self._tracks.values():
            # Must be same object type
            if track.object_type != obj.type:
                continue

            # Vehicle: match across the whole day on make/model or color+zone
            if obj.type in (ObjectType.TRUCK, ObjectType.CAR, ObjectType.VAN,
                             ObjectType.MOTORCYCLE, ObjectType.BICYCLE):
                if obj.make_model and track.make_model:
                    if obj.make_model.lower() == track.make_model.lower():
                        return track
                elif obj.color and track.color and obj.color == track.color:
                    # Same color + type in same or adjacent zone
                    if zone == track.current_zone or not track.current_zone:
                        return track

            # Person: match by attribute overlap + zone proximity within match window
            elif obj.type == ObjectType.PERSON:
                if _gap_minutes(track.last_seen, timestamp) > self._MATCH_WINDOW:
                    continue
                if obj.attributes and track.attributes:
                    overlap = set(obj.attributes) & set(track.attributes)
                    if overlap:
                        return track
                # Same zone, short time gap -> likely same person
                if zone == track.current_zone and _gap_minutes(track.last_seen, timestamp) <= 5:
                    return track

        return None

    def update(self, frame: FrameRecord) -> list[Track]:
        """
        Update tracks for all objects in a frame.

        Returns the list of Track objects updated/created for this frame.
        """
        updated: list[Track] = []

        for obj in frame.objects:
            existing = self._find_matching_track(obj, frame.zone, frame.timestamp)

            if existing:
                # Update existing track
                gap = _gap_minutes(existing.last_seen, frame.timestamp)
                if gap >= self._GAP_MINUTES:
                    existing.visit_count += 1
                    logger.debug(
                        "Track %s: visit #%d at %s",
                        existing.track_id, existing.visit_count, frame.timestamp,
                    )
                existing.last_seen = frame.timestamp
                existing.zone_history.append(frame.zone)
                existing.frame_ids.append(frame.frame_id)

                # Update consecutive zone frames for loitering
                if frame.zone == existing.current_zone or len(existing.zone_history) < 2:
                    existing.consecutive_zone_frames[frame.zone] = (
                        existing.consecutive_zone_frames.get(frame.zone, 0) + 1
                    )
                else:
                    # Moved zone — reset
                    existing.consecutive_zone_frames = {frame.zone: 1}

                # Refresh color / make_model if we now have more info
                if obj.color and not existing.color:
                    existing.color = obj.color
                if obj.make_model and not existing.make_model:
                    existing.make_model = obj.make_model

                updated.append(existing)
            else:
                # New track
                track_id = self._new_id(obj.type)
                track = Track(
                    track_id=track_id,
                    object_type=obj.type,
                    color=obj.color,
                    make_model=obj.make_model,
                    attributes=obj.attributes,
                    first_seen=frame.timestamp,
                    last_seen=frame.timestamp,
                    visit_count=1,
                    zone_history=[frame.zone],
                    frame_ids=[frame.frame_id],
                    consecutive_zone_frames={frame.zone: 1},
                )
                self._tracks[track_id] = track
                logger.debug("New track: %s at %s", track_id, frame.timestamp)
                updated.append(track)

        return updated

    @property
    def all_tracks(self) -> dict[str, Track]:
        return self._tracks

    def get_track(self, track_id: str) -> Optional[Track]:
        return self._tracks.get(track_id)

    def get_tracks_by_type(self, obj_type: ObjectType) -> list[Track]:
        return [t for t in self._tracks.values() if t.object_type == obj_type]

    def reset(self) -> None:
        """Clear all tracks (e.g., start of new day)."""
        self._tracks.clear()
        self._counter.clear()
