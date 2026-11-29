"""Tests for the alert engine."""
import pytest
import tempfile
from pathlib import Path
from drone_agent.alerts import AlertEngine
from drone_agent.models import Activity, DetectedObject, ObjectType, Severity
from tests.conftest import make_frame, make_person, make_truck


@pytest.fixture
def engine():
    return AlertEngine()


def test_night_person_alert_raised(engine):
    frame = make_frame(frame_id=1, timestamp="00:01", zone="main_gate")
    frame.objects = [make_person()]
    track = None
    alerts = engine.check(frame, [track])
    night_alerts = [a for a in alerts if a.rule_id == "NIGHT_PERSON"]
    assert len(night_alerts) == 1
    assert night_alerts[0].severity == Severity.HIGH


def test_no_night_alert_at_noon(engine):
    frame = make_frame(frame_id=1, timestamp="12:00", zone="main_gate")
    frame.objects = [make_person()]
    alerts = engine.check(frame, [None])
    night_alerts = [a for a in alerts if a.rule_id == "NIGHT_PERSON"]
    assert len(night_alerts) == 0


def test_loitering_alert_at_n_frames(engine):
    from drone_agent.tracker import Tracker
    tracker = Tracker()
    zone = "main_gate"
    # Need 5 consecutive frames to trigger
    alerts_accumulated = []
    for i in range(1, 7):
        f = make_frame(frame_id=i, timestamp=f"00:0{i}", zone=zone)
        f.objects = [make_person(attributes=["dark clothing"])]
        tracks = tracker.update(f)
        als = engine.check(f, tracks)
        alerts_accumulated.extend(als)

    loiter_alerts = [a for a in alerts_accumulated if a.rule_id == "LOITERING"]
    assert len(loiter_alerts) >= 1


def test_no_loitering_before_threshold(engine):
    from drone_agent.tracker import Tracker
    tracker = Tracker()
    zone = "main_gate"
    alerts_accumulated = []
    for i in range(1, 4):  # only 3 frames (< 5 threshold)
        f = make_frame(frame_id=i, timestamp=f"00:0{i}", zone=zone)
        f.objects = [make_person()]
        tracks = tracker.update(f)
        als = engine.check(f, tracks)
        alerts_accumulated.extend(als)

    loiter_alerts = [a for a in alerts_accumulated if a.rule_id == "LOITERING"]
    assert len(loiter_alerts) == 0


def test_loitering_no_duplicate_spam(engine):
    """Alert once, not on every subsequent frame."""
    from drone_agent.tracker import Tracker
    tracker = Tracker()
    zone = "main_gate"
    all_alerts = []
    for i in range(1, 15):  # 14 consecutive frames
        f = make_frame(frame_id=i, timestamp=f"00:{i:02d}", zone=zone)
        f.objects = [make_person(attributes=["dark clothing"])]
        tracks = tracker.update(f)
        als = engine.check(f, tracks)
        all_alerts.extend(als)

    loiter_alerts = [a for a in all_alerts if a.rule_id == "LOITERING"]
    assert len(loiter_alerts) == 1  # only once


def test_restricted_zone_alert(engine):
    frame = make_frame(frame_id=1, timestamp="14:30", zone="restricted_area")
    frame.objects = [make_person()]
    alerts = engine.check(frame, [None])
    rz_alerts = [a for a in alerts if a.rule_id == "RESTRICTED_ZONE"]
    assert len(rz_alerts) == 1
    assert rz_alerts[0].severity in (Severity.HIGH, Severity.MEDIUM)


def test_no_alert_normal_zone(engine):
    frame = make_frame(frame_id=1, timestamp="12:00", zone="garage")
    frame.objects = [make_truck()]
    alerts = engine.check(frame, [None])
    rz_alerts = [a for a in alerts if a.rule_id == "RESTRICTED_ZONE"]
    assert len(rz_alerts) == 0


def test_unknown_vehicle_night_alert(engine):
    frame = make_frame(frame_id=1, timestamp="23:00", zone="main_gate")
    frame.objects = [DetectedObject(type=ObjectType.CAR, color="red",
                                    make_model=None,  # unknown
                                    activity=Activity.PARKED, confidence=0.8)]
    alerts = engine.check(frame, [None])
    uv_alerts = [a for a in alerts if a.rule_id == "UNKNOWN_VEHICLE_NIGHT"]
    assert len(uv_alerts) == 1
    assert uv_alerts[0].severity == Severity.HIGH


def test_known_vehicle_night_no_unknown_alert(engine):
    frame = make_frame(frame_id=1, timestamp="23:00", zone="main_gate")
    frame.objects = [make_truck(color="blue", make_model="Ford F150")]
    alerts = engine.check(frame, [None])
    uv_alerts = [a for a in alerts if a.rule_id == "UNKNOWN_VEHICLE_NIGHT"]
    assert len(uv_alerts) == 0


def test_repeat_visitor_alert():
    from drone_agent.tracker import Tracker
    engine2 = AlertEngine()
    tracker = Tracker()

    # First visit
    f1 = make_frame(frame_id=1, timestamp="12:00", zone="main_gate")
    f1.objects = [make_truck()]
    tracks1 = tracker.update(f1)
    engine2.check(f1, tracks1)

    # Second visit (after gap)
    f2 = make_frame(frame_id=2, timestamp="15:00", zone="main_gate")
    f2.objects = [make_truck()]
    tracks2 = tracker.update(f2)
    alerts = engine2.check(f2, tracks2)

    rv_alerts = [a for a in alerts if a.rule_id == "REPEAT_VISITOR"]
    assert len(rv_alerts) >= 1


def test_low_altitude_safety_alert(engine):
    frame = make_frame(frame_id=1, timestamp="12:00", altitude_m=3.0)
    frame.objects = []
    alerts = engine.check_safety(frame)
    la_alerts = [a for a in alerts if a.rule_id == "DRONE_LOW_ALTITUDE"]
    assert len(la_alerts) == 1
    assert la_alerts[0].severity == Severity.SAFETY


def test_low_battery_safety_alert(engine):
    frame = make_frame(frame_id=1, timestamp="05:00", battery_pct=10.0)
    frame.objects = []
    alerts = engine.check_safety(frame)
    lb_alerts = [a for a in alerts if a.rule_id == "LOW_BATTERY"]
    assert len(lb_alerts) == 1
    assert lb_alerts[0].severity == Severity.SAFETY


def test_gps_jump_alert(engine):
    from drone_agent.models import FrameRecord
    f_prev = FrameRecord(frame_id=1, timestamp="12:00", zone="main_gate",
                         altitude_m=30.0, position_x=0.0, position_y=0.0)
    f_curr = FrameRecord(frame_id=2, timestamp="12:01", zone="perimeter",
                         altitude_m=30.0, position_x=1000.0, position_y=0.0)
    alerts = engine.check_safety(f_curr, f_prev)
    gps_alerts = [a for a in alerts if a.rule_id == "GPS_JUMP"]
    assert len(gps_alerts) == 1
