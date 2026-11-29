"""
SQLite storage layer: schema creation + repository methods.
Stores frames, objects, events, alerts, tracks.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Optional

from drone_agent.config import get_config
from drone_agent.models import Alert, DetectedObject, Event, FrameRecord, ObjectType, Severity, Track

logger = logging.getLogger(__name__)

CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS frames (
    frame_id    INTEGER PRIMARY KEY,
    timestamp   TEXT NOT NULL,
    zone        TEXT NOT NULL,
    altitude_m  REAL,
    position_x  REAL,
    position_y  REAL,
    battery_pct REAL,
    description TEXT
);
CREATE INDEX IF NOT EXISTS idx_frames_timestamp ON frames(timestamp);
CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone);

CREATE TABLE IF NOT EXISTS objects (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id    INTEGER NOT NULL,
    type        TEXT NOT NULL,
    color       TEXT,
    make_model  TEXT,
    attributes  TEXT,   -- JSON array
    activity    TEXT,
    confidence  REAL,
    FOREIGN KEY(frame_id) REFERENCES frames(frame_id)
);
CREATE INDEX IF NOT EXISTS idx_objects_frame ON objects(frame_id);
CREATE INDEX IF NOT EXISTS idx_objects_type ON objects(type);
CREATE INDEX IF NOT EXISTS idx_objects_color ON objects(color);
CREATE INDEX IF NOT EXISTS idx_objects_make_model ON objects(make_model);

CREATE TABLE IF NOT EXISTS events (
    event_id    INTEGER PRIMARY KEY,
    frame_id    INTEGER NOT NULL,
    timestamp   TEXT NOT NULL,
    zone        TEXT NOT NULL,
    description TEXT,
    track_ids   TEXT,   -- JSON array
    log_message TEXT,
    FOREIGN KEY(frame_id) REFERENCES frames(frame_id)
);
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_zone ON events(zone);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id       INTEGER PRIMARY KEY,
    rule_id        TEXT NOT NULL,
    severity       TEXT NOT NULL,
    timestamp      TEXT NOT NULL,
    zone           TEXT NOT NULL,
    message        TEXT NOT NULL,
    frame_ids      TEXT,       -- JSON array
    track_id       TEXT,
    recommendation TEXT
);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
CREATE INDEX IF NOT EXISTS idx_alerts_rule ON alerts(rule_id);
CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp);

CREATE TABLE IF NOT EXISTS tracks (
    track_id     TEXT PRIMARY KEY,
    object_type  TEXT NOT NULL,
    color        TEXT,
    make_model   TEXT,
    attributes   TEXT,   -- JSON array
    first_seen   TEXT,
    last_seen    TEXT,
    visit_count  INTEGER DEFAULT 1,
    zone_history TEXT,   -- JSON array
    frame_ids    TEXT    -- JSON array
);
CREATE INDEX IF NOT EXISTS idx_tracks_type ON tracks(object_type);
"""


class Storage:
    """SQLite storage repository."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        cfg = get_config()
        self._path = db_path or cfg.db_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        self._connect()

    def _connect(self) -> None:
        self._conn = sqlite3.connect(str(self._path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(CREATE_TABLES_SQL)
        self._conn.commit()
        logger.info("SQLite DB opened: %s", self._path)

    @property
    def conn(self) -> sqlite3.Connection:
        if not self._conn:
            self._connect()
        return self._conn  # type: ignore[return-value]

    # ── Writes ─────────────────────────────────────────────────────────────────

    def insert_frame(self, frame: FrameRecord) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO frames VALUES (?,?,?,?,?,?,?,?)",
            (frame.frame_id, frame.timestamp, frame.zone, frame.altitude_m,
             frame.position_x, frame.position_y, frame.battery_pct, frame.description),
        )

    def insert_objects(self, frame_id: int, objects: list[DetectedObject]) -> None:
        rows = [
            (frame_id, obj.type.value, obj.color, obj.make_model,
             json.dumps(obj.attributes), obj.activity.value, obj.confidence)
            for obj in objects
        ]
        self.conn.executemany(
            "INSERT INTO objects (frame_id,type,color,make_model,attributes,activity,confidence) "
            "VALUES (?,?,?,?,?,?,?)",
            rows,
        )

    def insert_event(self, event: Event) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO events VALUES (?,?,?,?,?,?,?)",
            (event.event_id, event.frame_id, event.timestamp, event.zone,
             event.description, json.dumps(event.track_ids), event.log_message),
        )

    def insert_alert(self, alert: Alert) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO alerts VALUES (?,?,?,?,?,?,?,?,?)",
            (alert.alert_id, alert.rule_id, alert.severity.value, alert.timestamp,
             alert.zone, alert.message, json.dumps(alert.frame_ids),
             alert.track_id, alert.recommendation),
        )

    def insert_track(self, track: Track) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO tracks VALUES (?,?,?,?,?,?,?,?,?,?)",
            (track.track_id, track.object_type.value, track.color, track.make_model,
             json.dumps(track.attributes), track.first_seen, track.last_seen,
             track.visit_count, json.dumps(track.zone_history), json.dumps(track.frame_ids)),
        )

    def commit(self) -> None:
        self.conn.commit()

    def bulk_insert_frames(self, frames: list[FrameRecord]) -> None:
        """Efficient batch insert of frames."""
        self.conn.executemany(
            "INSERT OR REPLACE INTO frames VALUES (?,?,?,?,?,?,?,?)",
            [(f.frame_id, f.timestamp, f.zone, f.altitude_m,
              f.position_x, f.position_y, f.battery_pct, f.description)
             for f in frames],
        )

    # ── Queries ────────────────────────────────────────────────────────────────

    def query_frames_by_time(self, from_time: str, to_time: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM frames WHERE timestamp BETWEEN ? AND ? ORDER BY timestamp",
            (from_time, to_time),
        ).fetchall()

    def query_objects_by_type(self, obj_type: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT o.*, f.timestamp, f.zone FROM objects o "
            "JOIN frames f ON o.frame_id = f.frame_id "
            "WHERE o.type = ? ORDER BY f.timestamp",
            (obj_type,),
        ).fetchall()

    def query_objects_by_filter(
        self,
        obj_type: Optional[str] = None,
        color: Optional[str] = None,
        make_model: Optional[str] = None,
        zone: Optional[str] = None,
    ) -> list[sqlite3.Row]:
        clauses, params = [], []
        if obj_type:
            clauses.append("o.type = ?")
            params.append(obj_type)
        if color:
            clauses.append("o.color LIKE ?")
            params.append(f"%{color}%")
        if make_model:
            clauses.append("o.make_model LIKE ?")
            params.append(f"%{make_model}%")
        if zone:
            clauses.append("f.zone = ?")
            params.append(zone)
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        return self.conn.execute(
            f"SELECT o.*, f.timestamp, f.zone FROM objects o "
            f"JOIN frames f ON o.frame_id = f.frame_id {where} ORDER BY f.timestamp",
            params,
        ).fetchall()

    def query_alerts_by_severity(self, severity: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM alerts WHERE severity = ? ORDER BY timestamp",
            (severity,),
        ).fetchall()

    def query_all_alerts(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM alerts ORDER BY timestamp").fetchall()

    def query_tracks(self, obj_type: Optional[str] = None) -> list[sqlite3.Row]:
        if obj_type:
            return self.conn.execute(
                "SELECT * FROM tracks WHERE object_type = ?", (obj_type,)
            ).fetchall()
        return self.conn.execute("SELECT * FROM tracks").fetchall()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None
