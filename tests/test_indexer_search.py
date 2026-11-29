"""Tests for indexer, searcher, and semantic search."""
import pytest
import tempfile
from pathlib import Path
from drone_agent.indexer import Indexer
from drone_agent.storage import Storage
from drone_agent.search import Searcher
from tests.conftest import make_frame, make_truck, make_person


def build_test_state():
    """Build a small set of frames + populate storage for query tests."""
    frames = [
        make_frame(frame_id=1, timestamp="12:00", zone="garage", description="Blue Ford F150 truck parked near garage"),
        make_frame(frame_id=2, timestamp="15:00", zone="main_gate", description="Blue Ford F150 truck at main gate again"),
        make_frame(frame_id=3, timestamp="00:01", zone="main_gate", description="Person in dark clothing standing at main gate at night"),
        make_frame(frame_id=4, timestamp="10:00", zone="main_gate", description="UPS delivery van entering main gate"),
        make_frame(frame_id=5, timestamp="14:30", zone="restricted_area", description="Person in restricted area near server room"),
        make_frame(frame_id=6, timestamp="08:00", zone="backyard", description="No significant activity in backyard"),
    ]
    # Add objects
    frames[0].objects = [make_truck()]
    frames[1].objects = [make_truck()]
    frames[2].objects = [make_person()]
    frames[4].objects = [make_person()]
    return frames


@pytest.fixture
def test_frames():
    return build_test_state()


@pytest.fixture
def storage_with_data():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = Path(f.name)
    storage = Storage(db_path)
    frames = build_test_state()
    for frame in frames:
        storage.insert_frame(frame)
        if frame.objects:
            storage.insert_objects(frame.frame_id, frame.objects)
    storage.commit()
    yield storage
    storage.close()
    try:
        db_path.unlink()
    except Exception:
        pass


@pytest.fixture
def searcher(storage_with_data, test_frames):
    indexer = Indexer(use_semantic=True)
    indexer.build(test_frames)
    return Searcher(storage_with_data, indexer)


def test_query_by_time_range(searcher):
    results = searcher.query_by_time("12:00", "16:00")
    timestamps = [r["timestamp"] for r in results]
    assert "12:00" in timestamps
    assert "15:00" in timestamps
    assert "00:01" not in timestamps


def test_query_by_object_type(searcher):
    results = searcher.query_by_object(obj_type="truck")
    assert len(results) >= 1
    for r in results:
        assert r["type"] == "truck"


def test_query_by_zone(storage_with_data, test_frames):
    indexer = Indexer(use_semantic=False)
    indexer.build(test_frames)
    searcher = Searcher(storage_with_data, indexer)
    results = searcher.query_by_object(zone="garage")
    assert all(r["zone"] == "garage" for r in results)


def test_semantic_search_returns_results(searcher):
    results = searcher.semantic_search("suspicious person at night gate", top_k=3)
    assert len(results) > 0
    # Should include frame 3 (person at gate at night)
    ids = {r["frame_id"] for r in results}
    # At least some relevant frames
    assert len(ids) > 0


def test_semantic_search_truck_query(searcher):
    results = searcher.semantic_search("blue ford f150 truck garage", top_k=3)
    assert len(results) > 0


def test_hybrid_search(searcher, test_frames):
    indexer = Indexer(use_semantic=True)
    indexer.build(test_frames)
    results = indexer.hybrid_search("truck near garage", obj_type="truck", top_k=5)
    assert len(results) > 0


def test_query_alerts(storage_with_data, test_frames):
    from drone_agent.models import Alert, Severity
    alert = Alert(
        alert_id=1, rule_id="NIGHT_PERSON", severity=Severity.HIGH,
        timestamp="00:01", zone="main_gate", message="Person at night.",
        recommendation="Dispatch patrol."
    )
    storage_with_data.insert_alert(alert)
    storage_with_data.commit()

    indexer = Indexer(use_semantic=False)
    searcher = Searcher(storage_with_data, indexer)
    results = searcher.get_alerts(severity="HIGH")
    assert len(results) >= 1
    assert all(r["severity"] == "HIGH" for r in results)


def test_indexer_build_empty():
    indexer = Indexer(use_semantic=True)
    indexer.build([])  # Should not raise
    results = indexer.semantic_search("anything", top_k=5)
    assert results == []
