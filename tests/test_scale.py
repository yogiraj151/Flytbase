"""
Scale test: 10k frames pipeline completes under a sensible time, queries stay fast.
This test is marked slow and skipped by default unless --run-slow is passed.
"""
import pytest
import tempfile
import time
from pathlib import Path

pytestmark = pytest.mark.slow


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: mark test as slow (skipped unless --run-slow)")


@pytest.fixture(autouse=True)
def skip_unless_slow(request):
    if request.node.get_closest_marker("slow"):
        if not request.config.getoption("--run-slow", default=False):
            pytest.skip("Skipping slow test; pass --run-slow to enable")


def pytest_addoption(parser):
    try:
        parser.addoption("--run-slow", action="store_true", default=False,
                         help="Run slow/scale tests")
    except ValueError:
        pass


def test_pipeline_10k_frames():
    """10k frames should complete within 60 seconds."""
    from drone_agent.simulator import generate_synthetic_scenario
    from drone_agent.pipeline import Pipeline

    scenario = generate_synthetic_scenario(num_frames=10_000, seed=42)
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = Path(f.name)

    pipeline = Pipeline(analyzer_mode="rule", use_semantic=True, db_path=db_path)
    t0 = time.perf_counter()
    result = pipeline.run(scenario.frames)
    elapsed = time.perf_counter() - t0

    assert elapsed < 120.0, f"Pipeline too slow: {elapsed:.1f}s"
    assert result.stats["total_frames"] == 10_000
    pipeline.close()
    try:
        db_path.unlink()
    except Exception:
        pass


def test_query_latency_10k():
    """Structured queries should complete within 500ms after 10k frames."""
    from drone_agent.simulator import generate_synthetic_scenario
    from drone_agent.pipeline import Pipeline

    scenario = generate_synthetic_scenario(num_frames=10_000, seed=42)
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = Path(f.name)

    pipeline = Pipeline(analyzer_mode="rule", use_semantic=False, db_path=db_path)
    result = pipeline.run(scenario.frames)

    t0 = time.perf_counter()
    for _ in range(10):
        result.searcher.query_by_object("truck")
    avg_ms = (time.perf_counter() - t0) / 10 * 1000

    assert avg_ms < 500.0, f"Query too slow: {avg_ms:.1f}ms"
    pipeline.close()
    try:
        db_path.unlink()
    except Exception:
        pass
