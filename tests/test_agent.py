"""Tests for the agent (offline router)."""
import pytest
import tempfile
from pathlib import Path

from drone_agent.agent.router_agent import RouterAgent
from drone_agent.agent.tools import AgentState
from drone_agent.models import Alert, Event, FrameRecord, ObjectType, Severity, Track
from tests.conftest import make_frame, make_truck, make_person


def build_state_with_data() -> AgentState:
    """Create a populated AgentState for agent tests."""
    frames = [
        make_frame(frame_id=1, timestamp="12:00", zone="garage",
                   description="Blue Ford F150 truck parked near garage"),
        make_frame(frame_id=2, timestamp="15:00", zone="main_gate",
                   description="Blue Ford F150 truck at main gate again"),
        make_frame(frame_id=3, timestamp="00:01", zone="main_gate",
                   description="Person in dark clothing standing at main gate"),
    ]
    frames[0].objects = [make_truck()]
    frames[1].objects = [make_truck()]
    frames[2].objects = [make_person()]

    events = [
        Event(event_id=1, frame_id=1, timestamp="12:00", zone="garage",
              description="truck", log_message="Blue Ford F150 spotted at Garage, 12:00."),
        Event(event_id=2, frame_id=2, timestamp="15:00", zone="main_gate",
              description="truck", log_message="Blue Ford F150 spotted at Main Gate, 15:00 (visit #2 today)."),
        Event(event_id=3, frame_id=3, timestamp="00:01", zone="main_gate",
              description="person", log_message="Person in dark clothing standing at Main Gate, 00:01."),
    ]

    alerts = [
        Alert(alert_id=1, rule_id="NIGHT_PERSON", severity=Severity.HIGH,
              timestamp="00:01", zone="main_gate",
              message="Person detected at Main Gate during nighttime hours, 00:01.",
              recommendation="Dispatch security patrol."),
        Alert(alert_id=2, rule_id="REPEAT_VISITOR", severity=Severity.INFO,
              timestamp="15:00", zone="main_gate",
              message="Blue Ford F150 has entered property 2 times today.",
              recommendation="Flag for review."),
    ]

    truck_track = Track(
        track_id="truck_1", object_type=ObjectType.TRUCK,
        color="blue", make_model="Ford F150",
        first_seen="12:00", last_seen="15:00", visit_count=2,
        zone_history=["garage", "main_gate"], frame_ids=[1, 2],
    )

    state = AgentState()
    state.frames = frames
    state.events = events
    state.alerts = alerts
    state.tracks = {"truck_1": truck_track}
    return state


@pytest.fixture
def agent_with_state():
    state = build_state_with_data()
    agent = RouterAgent()
    agent.set_state(state)
    return agent


def test_agent_answers_object_query(agent_with_state):
    response = agent_with_state.chat("What objects were detected in the video?")
    assert response  # Non-empty
    # Should mention truck or ford f150
    lower = response.lower()
    assert any(word in lower for word in ["truck", "ford", "person", "object", "blue"])


def test_agent_truck_history_known(agent_with_state):
    response = agent_with_state.chat("How many times did the Ford F150 truck enter today?")
    lower = response.lower()
    assert "2" in response or "twice" in lower or "two" in lower or "ford" in lower


def test_agent_night_person_query(agent_with_state):
    response = agent_with_state.chat("When was a person at the main gate at night?")
    lower = response.lower()
    assert "00:01" in response or "midnight" in lower or "night" in lower or "gate" in lower


def test_agent_alerts_query(agent_with_state):
    response = agent_with_state.chat("What were the most serious alerts?")
    lower = response.lower()
    assert "high" in lower or "night" in lower or "alert" in lower or "00:01" in response


def test_agent_summary(agent_with_state):
    response = agent_with_state.chat("Summarize the monitoring session")
    assert response
    assert len(response) > 20  # Non-trivial


def test_agent_recommendations(agent_with_state):
    response = agent_with_state.chat("What security actions should be taken?")
    lower = response.lower()
    assert any(word in lower for word in ["patrol", "dispatch", "review", "action", "recommend", "monitor"])


def test_agent_no_state_error():
    agent = RouterAgent()
    response = agent.chat("Hello")
    assert "not initialized" in response.lower()


def test_agent_conversation_memory(agent_with_state):
    agent_with_state.chat("What trucks were seen?")
    response2 = agent_with_state.chat("And how many times?")
    assert response2  # Should not crash; uses history
    assert len(agent_with_state.history) == 4  # 2 turns


def test_agent_reset_history(agent_with_state):
    agent_with_state.chat("Question 1")
    agent_with_state.reset_history()
    assert agent_with_state.history == []
