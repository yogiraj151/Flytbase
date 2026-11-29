"""
Integration tests for context manager and summarizer.
"""
import pytest
from drone_agent.context import ContextManager
from drone_agent.summarizer import Summarizer
from drone_agent.models import Alert, ObjectType, Severity
from tests.conftest import make_frame, make_truck, make_person


def test_context_add_frames():
    ctx = ContextManager(chunk_size=5)
    for i in range(10):
        f = make_frame(frame_id=i, timestamp=f"12:{i:02d}")
        ctx.add_frame(f, [], [])
    assert ctx.total_frames == 10


def test_context_creates_chunk_summaries():
    ctx = ContextManager(chunk_size=5)
    for i in range(12):
        f = make_frame(frame_id=i, timestamp=f"12:{i:02d}")
        f.objects = [make_truck()]
        ctx.add_frame(f, [], [])
    ctx.finalize()
    assert len(ctx.chunk_summaries) >= 2  # 12 frames / 5 = 2+ chunks


def test_context_session_summary():
    ctx = ContextManager(chunk_size=5)
    for i in range(8):
        f = make_frame(frame_id=i, timestamp=f"12:{i:02d}")
        ctx.add_frame(f, [], [])
    ctx.finalize()
    summary = ctx.get_session_summary()
    assert "frames" in summary.lower() or "chunk" in summary.lower()


def test_context_recent_frames():
    ctx = ContextManager(chunk_size=50)
    frames = [make_frame(frame_id=i) for i in range(20)]
    for f in frames:
        ctx.add_frame(f, [], [])
    recent = ctx.get_recent_context(n=5)
    assert len(recent) <= 5


def test_summarizer_one_sentence():
    frames = [make_frame(frame_id=i, zone="garage") for i in range(5)]
    alerts = [Alert(alert_id=1, rule_id="NIGHT_PERSON", severity=Severity.HIGH,
                    timestamp="00:01", zone="main_gate",
                    message="Person at night.")]
    summ = Summarizer(frames=frames, events=[], alerts=alerts, tracks={})
    sentence = summ.one_sentence_summary()
    assert "frame" in sentence.lower() or "monitor" in sentence.lower()
    assert len(sentence) > 10


def test_summarizer_timeline():
    frames = [make_frame(frame_id=i, timestamp=f"12:{i:02d}") for i in range(5)]
    alerts = [
        Alert(alert_id=1, rule_id="LOITERING", severity=Severity.HIGH,
              timestamp="00:05", zone="main_gate", message="Loitering alert."),
    ]
    from drone_agent.models import Event
    events = [Event(event_id=1, frame_id=1, timestamp="12:00", zone="garage",
                    description="truck", log_message="Truck at garage.")]
    summ = Summarizer(frames=frames, events=events, alerts=alerts, tracks={})
    timeline = summ.build_timeline()
    assert len(timeline) >= 1


def test_summarizer_full_summary_structure():
    frames = [make_frame(frame_id=i) for i in range(10)]
    summ = Summarizer(frames=frames, events=[], alerts=[], tracks={})
    full = summ.full_summary()
    assert "summary" in full
    assert "timeline" in full
    assert "stats" in full
    assert full["stats"]["frames"] == 10
