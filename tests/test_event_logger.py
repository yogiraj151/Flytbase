"""Tests for event logger."""
import pytest
from drone_agent.event_logger import build_log_message, EventLogger
from tests.conftest import make_frame, make_truck, make_person
from drone_agent.models import Track, ObjectType


def make_track(track_id="truck_1", visit_count=1):
    return Track(
        track_id=track_id,
        object_type=ObjectType.TRUCK,
        color="blue",
        make_model="Ford F150",
        first_seen="12:00",
        last_seen="12:00",
        visit_count=visit_count,
        zone_history=["garage"],
    )


def test_basic_log_message():
    frame = make_frame(timestamp="12:00", zone="garage")
    frame.objects = [make_truck()]
    track = make_track(visit_count=1)
    msg = build_log_message(frame, [track])
    assert "12:00" in msg
    assert "Ford F150" in msg
    assert "garage" in msg.lower() or "Garage" in msg


def test_visit_count_shown(capsys):
    frame = make_frame(timestamp="15:00", zone="main_gate")
    frame.objects = [make_truck()]
    track = make_track(visit_count=2)
    msg = build_log_message(frame, [track])
    assert "visit #2" in msg.lower() or "2" in msg


def test_no_message_for_empty_frame():
    frame = make_frame(description="No activity")
    frame.objects = []
    msg = build_log_message(frame, [])
    assert msg == ""


def test_person_log_message():
    frame = make_frame(timestamp="00:01", zone="main_gate")
    frame.objects = [make_person()]
    msg = build_log_message(frame, [None])
    assert "00:01" in msg


def test_logger_writes_to_file(tmp_path, monkeypatch):
    from drone_agent.config import AppConfig
    monkeypatch.setattr("drone_agent.event_logger.get_config",
                        lambda: type("C", (), {
                            "events_log_path": tmp_path / "events.log",
                            "zone_display": lambda self, z: z,
                        })())

    logger_obj = EventLogger.__new__(EventLogger)
    logger_obj._event_counter = 0
    logger_obj._file_handle = open(tmp_path / "events.log", "a")
    logger_obj._log_file = tmp_path / "events.log"

    frame = make_frame(timestamp="12:00", zone="garage")
    frame.objects = [make_truck()]
    # Monkeypatch cfg
    logger_obj._cfg = type("C", (), {
        "events_log_path": tmp_path / "events.log",
        "zone_display": lambda self, z: z,
    })()

    event = logger_obj.log_frame(frame, [None])
    logger_obj.close()
    contents = (tmp_path / "events.log").read_text()
    assert "12:00" in contents
