"""Tests for the tracker."""
import pytest
from drone_agent.tracker import Tracker
from drone_agent.models import ObjectType
from tests.conftest import make_frame, make_truck, make_person


@pytest.fixture
def tracker():
    return Tracker()


def test_new_track_created(tracker):
    frame = make_frame(frame_id=1, timestamp="12:00", zone="garage")
    frame.objects = [make_truck()]
    tracks = tracker.update(frame)
    assert len(tracks) == 1
    assert "truck" in tracks[0].track_id


def test_same_vehicle_reidentified_across_frames(tracker):
    # Frame 1: truck at garage
    f1 = make_frame(frame_id=1, timestamp="12:00", zone="garage")
    f1.objects = [make_truck(color="blue", make_model="Ford F150")]
    tracker.update(f1)

    # Frame 2: same truck at garage (small time gap)
    f2 = make_frame(frame_id=2, timestamp="12:05", zone="garage")
    f2.objects = [make_truck(color="blue", make_model="Ford F150")]
    tracks = tracker.update(f2)

    # Should reuse the same track (not create a new one)
    assert len(tracker.all_tracks) == 1
    track = list(tracker.all_tracks.values())[0]
    assert track.frame_ids == [1, 2]


def test_visit_count_increments(tracker):
    # First visit at 12:00
    f1 = make_frame(frame_id=1, timestamp="12:00", zone="main_gate")
    f1.objects = [make_truck(color="blue", make_model="Ford F150")]
    tracker.update(f1)

    # Return after 10+ minute gap at 15:00
    f2 = make_frame(frame_id=2, timestamp="15:00", zone="main_gate")
    f2.objects = [make_truck(color="blue", make_model="Ford F150")]
    tracker.update(f2)

    track = list(tracker.all_tracks.values())[0]
    assert track.visit_count == 2


def test_different_vehicles_separate_tracks(tracker):
    f1 = make_frame(frame_id=1, timestamp="12:00", zone="garage")
    f1.objects = [make_truck(color="blue", make_model="Ford F150")]
    tracker.update(f1)

    f2 = make_frame(frame_id=2, timestamp="12:05", zone="main_gate")
    from drone_agent.models import DetectedObject, Activity
    f2.objects = [DetectedObject(type=ObjectType.CAR, color="white", make_model="Toyota Camry",
                                 activity=Activity.ENTERING, confidence=0.9)]
    tracker.update(f2)

    assert len(tracker.all_tracks) == 2


def test_person_track_created(tracker):
    f = make_frame(frame_id=1, timestamp="00:01", zone="main_gate")
    f.objects = [make_person()]
    tracks = tracker.update(f)
    assert len(tracks) == 1
    assert tracks[0].object_type == ObjectType.PERSON


def test_consecutive_zone_frames_tracked(tracker):
    zone = "main_gate"
    for i in range(1, 7):
        f = make_frame(frame_id=i, timestamp=f"00:0{i}", zone=zone)
        f.objects = [make_person(attributes=["dark clothing"])]
        tracker.update(f)

    track = tracker.get_tracks_by_type(ObjectType.PERSON)[0]
    assert track.consecutive_zone_frames.get(zone, 0) >= 5


def test_zone_history_recorded(tracker):
    f1 = make_frame(frame_id=1, timestamp="12:00", zone="main_gate")
    f1.objects = [make_truck()]
    tracker.update(f1)

    f2 = make_frame(frame_id=2, timestamp="12:30", zone="garage")
    f2.objects = [make_truck()]
    tracker.update(f2)

    track = list(tracker.all_tracks.values())[0]
    assert "main_gate" in track.zone_history
    assert "garage" in track.zone_history


def test_tracker_reset():
    tracker = Tracker()
    f = make_frame(frame_id=1); f.objects = [make_truck()]
    tracker.update(f)
    assert len(tracker.all_tracks) == 1
    tracker.reset()
    assert len(tracker.all_tracks) == 0
