"""Tests for the ingestion layer."""
import pytest
from drone_agent.ingestion import Ingestion
from tests.conftest import make_raw_frame


def test_basic_ingest():
    ing = Ingestion()
    raw = make_raw_frame(frame_id=1, timestamp="12:00", zone="main_gate")
    record = ing.ingest(raw)
    assert record is not None
    assert record.frame_id == 1
    assert record.timestamp == "12:00"
    assert record.zone == "main_gate"


def test_malformed_timestamp_fallback():
    ing = Ingestion()
    raw = make_raw_frame(frame_id=1, timestamp="INVALID")
    record = ing.ingest(raw)
    assert record is not None
    assert record.timestamp == "00:00"


def test_completely_invalid_timestamp():
    ing = Ingestion()
    raw = make_raw_frame(frame_id=1, timestamp="25:70")
    record = ing.ingest(raw)
    assert record is not None
    assert record.timestamp == "00:00"


def test_empty_timestamp_fallback():
    ing = Ingestion()
    raw = make_raw_frame(frame_id=1, timestamp="")
    record = ing.ingest(raw)
    assert record is not None
    assert record.timestamp == "00:00"


def test_missing_zone_defaults_to_unknown():
    ing = Ingestion()
    raw = make_raw_frame(frame_id=1, zone="")
    record = ing.ingest(raw)
    assert record is not None
    assert record.zone == "unknown"


def test_zone_normalization():
    ing = Ingestion()
    raw = make_raw_frame(frame_id=1, zone="Main Gate")
    record = ing.ingest(raw)
    assert record.zone == "main_gate"


def test_duplicate_frame_id():
    ing = Ingestion()
    raw1 = make_raw_frame(frame_id=5, timestamp="10:00")
    raw2 = make_raw_frame(frame_id=5, timestamp="11:00")
    r1 = ing.ingest(raw1)
    r2 = ing.ingest(raw2)
    assert r1 is not None
    assert r2 is not None
    assert ing.stats["duplicates"] == 1


def test_out_of_order_detection():
    ing = Ingestion()
    frames = [
        make_raw_frame(frame_id=1, timestamp="10:00"),
        make_raw_frame(frame_id=2, timestamp="09:00"),  # out of order
    ]
    records = ing.ingest_all(frames)
    assert len(records) == 2
    assert ing.stats["out_of_order"] >= 1


def test_empty_description_handled():
    ing = Ingestion()
    raw = make_raw_frame(frame_id=1, description="")
    record = ing.ingest(raw)
    assert record is not None
    assert record.description == ""


def test_ingest_all_returns_all_valid():
    ing = Ingestion()
    raws = [make_raw_frame(frame_id=i, timestamp=f"{8+i:02d}:00") for i in range(5)]
    records = ing.ingest_all(raws)
    assert len(records) == 5
