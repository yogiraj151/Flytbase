"""
Shared test fixtures and helpers.
"""
import sys
from pathlib import Path

# Add src to path for all tests
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
import tempfile
from pathlib import Path as _Path

from drone_agent.models import (
    Activity, DetectedObject, Event, FrameRecord, ObjectType, RawFrame, Severity, Track
)
from drone_agent.pipeline import Pipeline
from drone_agent.simulator import load_scenario


def make_frame(
    frame_id: int = 1,
    timestamp: str = "12:00",
    zone: str = "main_gate",
    description: str = "No activity",
    altitude_m: float = 30.0,
    battery_pct: float = 80.0,
) -> FrameRecord:
    return FrameRecord(
        frame_id=frame_id,
        timestamp=timestamp,
        zone=zone,
        altitude_m=altitude_m,
        battery_pct=battery_pct,
        description=description,
    )


def make_raw_frame(**kwargs) -> RawFrame:
    defaults = dict(
        frame_id=1, timestamp="12:00", zone="main_gate",
        description="No activity", altitude_m=30.0, battery_pct=80.0
    )
    defaults.update(kwargs)
    return RawFrame(**defaults)


def make_person(activity=Activity.STANDING, attributes=None) -> DetectedObject:
    return DetectedObject(
        type=ObjectType.PERSON,
        activity=activity,
        attributes=attributes or [],
        confidence=0.9,
    )


def make_truck(color="blue", make_model="Ford F150") -> DetectedObject:
    return DetectedObject(
        type=ObjectType.TRUCK,
        color=color,
        make_model=make_model,
        activity=Activity.PARKED,
        confidence=0.95,
    )


@pytest.fixture
def day_scenario():
    path = Path(__file__).parent.parent / "data" / "scenarios" / "day_scenario.json"
    return load_scenario(path)


@pytest.fixture
def night_scenario():
    path = Path(__file__).parent.parent / "data" / "scenarios" / "night_intrusion.json"
    return load_scenario(path)


@pytest.fixture
def edge_scenario():
    path = Path(__file__).parent.parent / "data" / "scenarios" / "edge_cases.json"
    return load_scenario(path)


@pytest.fixture
def tmp_pipeline():
    """Pipeline with a temp DB."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = _Path(f.name)
    pipeline = Pipeline(analyzer_mode="rule", use_semantic=True, db_path=db_path)
    yield pipeline
    pipeline.close()
    try:
        db_path.unlink()
    except Exception:
        pass


@pytest.fixture
def day_result(day_scenario, tmp_pipeline):
    return tmp_pipeline.run(day_scenario.frames)
