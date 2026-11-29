"""Tests for the rule-based analyzer."""
import pytest
from drone_agent.analyzer.rule_based import RuleBasedAnalyzer
from drone_agent.models import Activity, ObjectType
from tests.conftest import make_frame


@pytest.fixture
def analyzer():
    return RuleBasedAnalyzer()


def test_blue_ford_f150_detected(analyzer):
    frame = make_frame(description="Blue Ford F150 truck parked near garage")
    objects = analyzer.analyze(frame)
    assert len(objects) == 1
    obj = objects[0]
    assert obj.type == ObjectType.TRUCK
    assert obj.color == "blue"
    assert obj.make_model == "Ford F150"


def test_person_detected(analyzer):
    frame = make_frame(description="Person in dark clothing standing at main gate")
    objects = analyzer.analyze(frame)
    assert len(objects) >= 1
    person = next((o for o in objects if o.type == ObjectType.PERSON), None)
    assert person is not None
    assert "dark clothing" in person.attributes


def test_empty_description_returns_empty(analyzer):
    frame = make_frame(description="")
    objects = analyzer.analyze(frame)
    assert objects == []


def test_clear_scene_returns_empty(analyzer):
    frame = make_frame(description="No significant activity detected, area clear")
    objects = analyzer.analyze(frame)
    assert objects == []


def test_ups_delivery_truck(analyzer):
    frame = make_frame(description="Brown UPS delivery truck entering at main gate")
    objects = analyzer.analyze(frame)
    assert len(objects) >= 1
    van = objects[0]
    assert van.type in (ObjectType.VAN, ObjectType.TRUCK)


def test_activity_extraction_standing(analyzer):
    frame = make_frame(description="Person standing at the entrance")
    objects = analyzer.analyze(frame)
    assert len(objects) >= 1
    assert objects[0].activity == Activity.STANDING


def test_activity_extraction_walking(analyzer):
    frame = make_frame(description="Person walking through backyard")
    objects = analyzer.analyze(frame)
    assert len(objects) >= 1
    assert objects[0].activity == Activity.WALKING


def test_activity_loitering(analyzer):
    frame = make_frame(description="Person loitering at main gate")
    objects = analyzer.analyze(frame)
    assert len(objects) >= 1
    assert objects[0].activity == Activity.LOITERING


def test_color_extraction(analyzer):
    for color in ["red", "blue", "white", "black", "silver"]:
        frame = make_frame(description=f"{color.capitalize()} car parked at garage")
        objects = analyzer.analyze(frame)
        if objects:
            assert objects[0].color == color.lower()


def test_white_toyota_camry(analyzer):
    frame = make_frame(description="White Toyota Camry sedan entering through main gate")
    objects = analyzer.analyze(frame)
    assert len(objects) >= 1
    assert objects[0].make_model == "Toyota Camry"
    assert objects[0].color == "white"


def test_unknown_object(analyzer):
    frame = make_frame(description="Something unusual seen near backyard fence")
    objects = analyzer.analyze(frame)
    # May return an unknown object or empty; should not crash
    for obj in objects:
        assert obj.type is not None


def test_confidence_known_vehicle(analyzer):
    frame = make_frame(description="Blue Ford F150 at gate")
    objects = analyzer.analyze(frame)
    assert objects[0].confidence >= 0.9
