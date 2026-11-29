"""Tests for the Vercel API's lightweight processing path."""
import sys

import pytest

from api.index import RunRequest, run_pipeline
from drone_agent.indexer import Indexer
from tests.conftest import make_frame, make_truck


def test_api_run_avoids_loading_sentence_transformer(monkeypatch):
    def fail_if_loaded():
        pytest.fail("The serverless API should use the lightweight TF-IDF index")

    monkeypatch.setattr("drone_agent.indexer._try_import_sbert", fail_if_loaded)

    data = run_pipeline(RunRequest())

    assert data["stats"]["total_frames"] == 48
    assert data["events"]
    assert data["alerts"]
    assert data["tracks"]


def test_hybrid_search_works_without_sklearn(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", None)
    frames = [
        make_frame(
            frame_id=1,
            zone="garage",
            description="Blue Ford F150 truck parked near garage",
        ),
        make_frame(
            frame_id=2,
            zone="main_gate",
            description="Person standing at the main gate",
        ),
    ]
    frames[0].objects = [make_truck()]
    indexer = Indexer(use_semantic=True, prefer_sbert=False)

    indexer.build(frames)
    results = indexer.hybrid_search("blue truck", obj_type="truck")

    assert [result["frame_id"] for result in results] == [1]
