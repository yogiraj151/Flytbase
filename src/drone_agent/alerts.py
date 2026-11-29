"""
Stateful, configurable alert engine.

Rules (all from config/rules.yaml):
- NIGHT_PERSON: person 22:00-06:00
- LOITERING: person in same zone >= N consecutive frames
- RESTRICTED_ZONE: person/vehicle in restricted zone
- UNKNOWN_VEHICLE_NIGHT: unrecognized vehicle at night
- REPEAT_VISITOR: same vehicle >= 2 visits
- DRONE_LOW_ALTITUDE / LOW_BATTERY / GPS_JUMP: safety alerts

Features:
- Cooldown/dedup per (rule_id, entity) to prevent spam
- Alert format: "[HIGH] Person loitering at main gate, 00:01."
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional

from drone_agent.config import get_config
from drone_agent.models import Alert, DetectedObject, FrameRecord, ObjectType, Severity, Track
from drone_agent.agent.recommendations import get_recommendation

logger = logging.getLogger(__name__)


def _minutes(ts: str) -> int:
    try:
        h, m = map(int, ts.split(":"))
        return h * 60 + m
    except ValueError:
        return 0


def _is_night(ts: str, night_start: int = 22, night_end: int = 6) -> bool:
    h = _minutes(ts) // 60
    return h >= night_start or h < night_end


class AlertEngine:
    """
    Stateful alert engine with cooldown tracking.
    All thresholds read from AppConfig (rules.yaml).
    """

    def __init__(self) -> None:
        self._cfg = get_config()
        self._cooldowns: dict[str, int] = {}  # key -> last_alert_minute
        self._alert_counter = 0
        self._alerts_today: list[Alert] = []
        self._log_file = self._open_log()

    def _open_log(self):
        path = self._cfg.alerts_log_path
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            return open(path, "a", encoding="utf-8")
        except OSError:
            return None

    def _cooldown_key(self, rule_id: str, entity_id: str = "") -> str:
        return f"{rule_id}::{entity_id}"

    def _in_cooldown(self, rule_id: str, entity_id: str, timestamp: str) -> bool:
        """Return True if this rule/entity is still in cooldown."""
        key = self._cooldown_key(rule_id, entity_id)
        last = self._cooldowns.get(key)
        if last is None:
            return False
        cooldown_min = self._cfg.alert_cooldown_seconds // 60
        return (_minutes(timestamp) - last) < cooldown_min

    def _set_cooldown(self, rule_id: str, entity_id: str, timestamp: str) -> None:
        key = self._cooldown_key(rule_id, entity_id)
        self._cooldowns[key] = _minutes(timestamp)

    def _emit(
        self,
        rule_id: str,
        severity: Severity,
        message: str,
        timestamp: str,
        zone: str,
        frame_ids: list[int],
        track_id: Optional[str] = None,
    ) -> Alert:
        self._alert_counter += 1
        rec = get_recommendation(rule_id, zone)
        alert = Alert(
            alert_id=self._alert_counter,
            rule_id=rule_id,
            severity=severity,
            timestamp=timestamp,
            zone=zone,
            message=message,
            frame_ids=frame_ids,
            track_id=track_id,
            recommendation=rec,
        )
        self._alerts_today.append(alert)

        line = f"[{severity.value}] {message} | Rec: {rec}"
        logger.warning("ALERT: %s", line)
        if self._log_file:
            try:
                self._log_file.write(f"[{timestamp}] {line}\n")
                self._log_file.flush()
            except OSError:
                pass

        return alert

    # ── Rule implementations ───────────────────────────────────────────────────

    def _check_night_person(
        self, frame: FrameRecord, obj: DetectedObject, track: Optional[Track]
    ) -> Optional[Alert]:
        if obj.type != ObjectType.PERSON:
            return None
        if not _is_night(frame.timestamp, self._cfg.night_start, self._cfg.night_end):
            return None
        entity_id = track.track_id if track else f"person_{frame.frame_id}"
        if self._in_cooldown("NIGHT_PERSON", entity_id, frame.timestamp):
            return None
        self._set_cooldown("NIGHT_PERSON", entity_id, frame.timestamp)
        cfg_zone = self._cfg.zone_display(frame.zone)
        return self._emit(
            "NIGHT_PERSON", Severity.HIGH,
            f"Person detected at {cfg_zone} during nighttime hours, {frame.timestamp}.",
            frame.timestamp, frame.zone, [frame.frame_id],
            track_id=entity_id,
        )

    def _check_loitering(
        self, frame: FrameRecord, obj: DetectedObject, track: Optional[Track]
    ) -> Optional[Alert]:
        if obj.type != ObjectType.PERSON or not track:
            return None
        consec = track.consecutive_zone_frames.get(frame.zone, 0)
        if consec < self._cfg.loitering_frames:
            return None
        if track.loitering_alerted:
            return None  # don't re-alert
        track.loitering_alerted = True
        cfg_zone = self._cfg.zone_display(frame.zone)
        return self._emit(
            "LOITERING", Severity.HIGH,
            f"Person loitering at {cfg_zone}, {frame.timestamp} ({consec} consecutive frames).",
            frame.timestamp, frame.zone, track.frame_ids[-5:],
            track_id=track.track_id,
        )

    def _check_restricted_zone(
        self, frame: FrameRecord, obj: DetectedObject, track: Optional[Track]
    ) -> Optional[Alert]:
        if not self._cfg.is_restricted(frame.zone):
            return None
        entity_id = track.track_id if track else f"obj_{frame.frame_id}"
        if self._in_cooldown("RESTRICTED_ZONE", entity_id, frame.timestamp):
            return None
        self._set_cooldown("RESTRICTED_ZONE", entity_id, frame.timestamp)
        severity = Severity(self._cfg.restricted_zone_severity)
        cfg_zone = self._cfg.zone_display(frame.zone)
        return self._emit(
            "RESTRICTED_ZONE", severity,
            f"{obj.display_name.capitalize()} in restricted zone '{cfg_zone}', {frame.timestamp}.",
            frame.timestamp, frame.zone, [frame.frame_id],
            track_id=entity_id,
        )

    def _check_unknown_vehicle_night(
        self, frame: FrameRecord, obj: DetectedObject, track: Optional[Track]
    ) -> Optional[Alert]:
        if obj.type not in (ObjectType.TRUCK, ObjectType.CAR, ObjectType.VAN,
                             ObjectType.VEHICLE, ObjectType.MOTORCYCLE):
            return None
        if not _is_night(frame.timestamp, self._cfg.night_start, self._cfg.night_end):
            return None
        if obj.make_model:  # known vehicle
            return None
        entity_id = track.track_id if track else f"vehicle_{frame.frame_id}"
        if self._in_cooldown("UNKNOWN_VEHICLE_NIGHT", entity_id, frame.timestamp):
            return None
        self._set_cooldown("UNKNOWN_VEHICLE_NIGHT", entity_id, frame.timestamp)
        cfg_zone = self._cfg.zone_display(frame.zone)
        return self._emit(
            "UNKNOWN_VEHICLE_NIGHT", Severity.HIGH,
            f"Unknown vehicle detected at {cfg_zone} at night, {frame.timestamp}.",
            frame.timestamp, frame.zone, [frame.frame_id],
            track_id=entity_id,
        )

    def _check_repeat_visitor(
        self, frame: FrameRecord, obj: DetectedObject, track: Optional[Track]
    ) -> Optional[Alert]:
        if not track:
            return None
        if obj.type not in (ObjectType.TRUCK, ObjectType.CAR, ObjectType.VAN,
                             ObjectType.VEHICLE, ObjectType.MOTORCYCLE):
            return None
        if track.visit_count < self._cfg.repeat_visitor_min:
            return None
        entity_id = track.track_id
        cooldown_key = f"REPEAT_VISITOR_v{track.visit_count}"
        if self._in_cooldown(cooldown_key, entity_id, frame.timestamp):
            return None
        self._set_cooldown(cooldown_key, entity_id, frame.timestamp)
        cfg_zone = self._cfg.zone_display(frame.zone)
        return self._emit(
            "REPEAT_VISITOR", Severity.INFO,
            f"{track.display_name} has entered property {track.visit_count} times today "
            f"(last seen at {cfg_zone}, {frame.timestamp}).",
            frame.timestamp, frame.zone, [frame.frame_id],
            track_id=entity_id,
        )

    # ── Safety alerts ──────────────────────────────────────────────────────────

    def check_safety(self, frame: FrameRecord, prev_frame: Optional[FrameRecord] = None) -> list[Alert]:
        """Check drone safety conditions (altitude, battery, GPS jump)."""
        alerts: list[Alert] = []

        if frame.altitude_m is not None and frame.altitude_m < self._cfg.low_altitude_m:
            if not self._in_cooldown("DRONE_LOW_ALTITUDE", "", frame.timestamp):
                self._set_cooldown("DRONE_LOW_ALTITUDE", "", frame.timestamp)
                alerts.append(self._emit(
                    "DRONE_LOW_ALTITUDE", Severity.SAFETY,
                    f"Drone low altitude warning: {frame.altitude_m:.1f}m at {frame.timestamp}.",
                    frame.timestamp, frame.zone, [frame.frame_id],
                ))

        if frame.battery_pct is not None and frame.battery_pct < self._cfg.low_battery_pct:
            if not self._in_cooldown("LOW_BATTERY", "", frame.timestamp):
                self._set_cooldown("LOW_BATTERY", "", frame.timestamp)
                alerts.append(self._emit(
                    "LOW_BATTERY", Severity.SAFETY,
                    f"Drone low battery: {frame.battery_pct:.1f}% at {frame.timestamp}.",
                    frame.timestamp, frame.zone, [frame.frame_id],
                ))

        if prev_frame and frame.position_x is not None and prev_frame.position_x is not None:
            dist = math.sqrt(
                (frame.position_x - prev_frame.position_x) ** 2
                + ((frame.position_y or 0) - (prev_frame.position_y or 0)) ** 2
            )
            if dist > self._cfg.gps_jump_meters:
                if not self._in_cooldown("GPS_JUMP", "", frame.timestamp):
                    self._set_cooldown("GPS_JUMP", "", frame.timestamp)
                    alerts.append(self._emit(
                        "GPS_JUMP", Severity.SAFETY,
                        f"GPS position jump detected: {dist:.0f}m at {frame.timestamp}.",
                        frame.timestamp, frame.zone, [frame.frame_id],
                    ))

        return alerts

    # ── Main entry ─────────────────────────────────────────────────────────────

    def check(
        self,
        frame: FrameRecord,
        tracks: list[Track],
        prev_frame: Optional[FrameRecord] = None,
    ) -> list[Alert]:
        """
        Run all alert rules for a frame.

        Parameters
        ----------
        frame : FrameRecord
            Processed frame with objects populated.
        tracks : list[Track]
            Updated tracks (parallel to frame.objects).
        prev_frame : FrameRecord | None
            Previous frame for GPS jump detection.

        Returns
        -------
        list[Alert]
            All alerts triggered for this frame.
        """
        alerts: list[Alert] = []

        # Safety checks (drone health)
        alerts.extend(self.check_safety(frame, prev_frame))

        # Object-level checks
        for i, obj in enumerate(frame.objects):
            track = tracks[i] if i < len(tracks) else None
            for check_fn in [
                self._check_night_person,
                self._check_loitering,
                self._check_restricted_zone,
                self._check_unknown_vehicle_night,
                self._check_repeat_visitor,
            ]:
                result = check_fn(frame, obj, track)
                if result:
                    alerts.append(result)

        return alerts

    @property
    def all_alerts(self) -> list[Alert]:
        return list(self._alerts_today)

    def close(self) -> None:
        if self._log_file:
            self._log_file.close()
