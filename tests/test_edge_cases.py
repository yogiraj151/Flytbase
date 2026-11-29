"""Tests for edge cases: malformed input, unknown objects, out-of-order, etc."""
import pytest
from drone_agent.ingestion import Ingestion
from drone_agent.analyzer.rule_based import RuleBasedAnalyzer
from drone_agent.models import ObjectType
from tests.conftest import make_frame, make_raw_frame


def test_malformed_timestamp_handled():
    ing = Ingestion()
    raw = make_raw_frame(frame_id=1, timestamp="abc:xyz")
    record = ing.ingest(raw)
    assert record is not None
    assert record.timestamp == "00:00"


def test_duplicate_frame_ids_accepted():
    ing = Ingestion()
    raws = [make_raw_frame(frame_id=5, timestamp="10:00"), make_raw_frame(frame_id=5, timestamp="11:00")]
    records = ing.ingest_all(raws)
    assert len(records) == 2
    assert ing.stats["duplicates"] == 1


def test_out_of_order_frames_processed():
    ing = Ingestion()
    raws = [
        make_raw_frame(frame_id=1, timestamp="10:00"),
        make_raw_frame(frame_id=2, timestamp="08:00"),  # out of order
        make_raw_frame(frame_id=3, timestamp="11:00"),
    ]
    records = ing.ingest_all(raws)
    assert len(records) == 3
    assert ing.stats["out_of_order"] >= 1


def test_empty_description_no_crash():
    analyzer = RuleBasedAnalyzer()
    frame = make_frame(description="")
    objects = analyzer.analyze(frame)
    assert objects == []


def test_unknown_object_type():
    analyzer = RuleBasedAnalyzer()
    frame = make_frame(description="Something unusual seen near fence")
    objects = analyzer.analyze(frame)
    # May return 0 or more; all should be valid models
    for obj in objects:
        assert obj.type in list(ObjectType)


def test_missing_zone_defaults_unknown():
    ing = Ingestion()
    raw = make_raw_frame(frame_id=1, zone=None)
    record = ing.ingest(raw)
    assert record.zone == "unknown"


def test_all_edge_case_scenario():
    """Run the edge_cases.json scenario end-to-end without crash."""
    import tempfile
    from pathlib import Path
    from drone_agent.pipeline import Pipeline
    from drone_agent.simulator import load_scenario

    scenario_path = Path(__file__).parent.parent / "data" / "scenarios" / "edge_cases.json"
    scenario = load_scenario(scenario_path)

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = Path(f.name)

    pipeline = Pipeline(analyzer_mode="rule", use_semantic=True, db_path=db_path)
    result = pipeline.run(scenario.frames)

    assert result.stats["total_frames"] > 0
    pipeline.close()
    try:
        db_path.unlink()
    except Exception:
        pass


def test_very_long_description():
    analyzer = RuleBasedAnalyzer()
    long_desc = "A " * 500 + "blue Ford F150 truck at the garage"
    frame = make_frame(description=long_desc)
    objects = analyzer.analyze(frame)
    # Should still detect the truck
    truck = next((o for o in objects if o.type == ObjectType.TRUCK), None)
    assert truck is not None


def test_none_timestamp_handled():
    ing = Ingestion()
    raw = make_raw_frame(frame_id=1, timestamp="")
    record = ing.ingest(raw)
    assert record is not None
