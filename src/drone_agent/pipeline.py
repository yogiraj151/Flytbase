"""
Pipeline: orchestrates ingest -> analyze -> track -> log -> alert -> index -> store.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

from drone_agent.agent.tools import AgentState
from drone_agent.alerts import AlertEngine
from drone_agent.analyzer import get_analyzer
from drone_agent.context import ContextManager
from drone_agent.event_logger import EventLogger
from drone_agent.indexer import Indexer
from drone_agent.ingestion import Ingestion
from drone_agent.models import Alert, Event, FrameRecord, RawFrame
from drone_agent.search import Searcher
from drone_agent.storage import Storage
from drone_agent.summarizer import Summarizer
from drone_agent.tracker import Tracker

logger = logging.getLogger(__name__)


class PipelineResult:
    """Holds all outputs from a pipeline run."""

    def __init__(self) -> None:
        self.frames: list[FrameRecord] = []
        self.events: list[Event] = []
        self.alerts: list[Alert] = []
        self.searcher: Optional[Searcher] = None
        self.summarizer: Optional[Summarizer] = None
        self.agent_state: AgentState = AgentState()
        self.stats: dict = {}


class Pipeline:
    """
    End-to-end processing pipeline.

    Usage:
        pipeline = Pipeline(analyzer_mode="rule", use_semantic=True)
        result = pipeline.run(raw_frames)
    """

    def __init__(
        self,
        analyzer_mode: str = "rule",
        use_semantic: bool = True,
        db_path: Optional[Path] = None,
        prefer_sbert: bool = True,
    ) -> None:
        self._analyzer = get_analyzer(analyzer_mode)
        self._tracker = Tracker()
        self._event_logger = EventLogger()
        self._alert_engine = AlertEngine()
        self._storage = Storage(db_path)
        self._indexer = Indexer(use_semantic=use_semantic, prefer_sbert=prefer_sbert)
        self._context = ContextManager()
        self._ingestion = Ingestion()

    def run(self, raw_frames: list[RawFrame]) -> PipelineResult:
        """
        Process a list of raw frames through the full pipeline.

        Returns a PipelineResult with all data populated.
        """
        result = PipelineResult()
        t_start = time.perf_counter()

        # ── Ingestion ──────────────────────────────────────────────────────────
        frames = self._ingestion.ingest_all(raw_frames)
        logger.info("Ingested %d frames.", len(frames))

        # ── Frame processing loop ──────────────────────────────────────────────
        prev_frame: Optional[FrameRecord] = None
        batch_size = 100  # commit to DB every N frames

        for i, frame in enumerate(frames):
            # 1. Analyze
            frame.objects = self._analyzer.analyze(frame)

            # 2. Track
            tracks = self._tracker.update(frame)

            # 3. Log events
            event = self._event_logger.log_frame(frame, tracks)
            frame_events = [event] if event else []

            # 4. Alert
            frame_alerts = self._alert_engine.check(frame, tracks, prev_frame)

            # 5. Context
            self._context.add_frame(frame, frame_events, frame_alerts)

            # 6. Accumulate
            result.frames.append(frame)
            result.events.extend(frame_events)
            result.alerts.extend(frame_alerts)

            # 7. Store to DB (batch)
            self._storage.insert_frame(frame)
            if frame.objects:
                self._storage.insert_objects(frame.frame_id, frame.objects)
            for ev in frame_events:
                self._storage.insert_event(ev)
            for al in frame_alerts:
                self._storage.insert_alert(al)

            if (i + 1) % batch_size == 0:
                self._storage.commit()
                logger.debug("Committed batch at frame %d", i + 1)

            prev_frame = frame

        # ── Final commit ───────────────────────────────────────────────────────
        self._storage.commit()
        self._context.finalize()

        # ── Persist tracks ─────────────────────────────────────────────────────
        for track in self._tracker.all_tracks.values():
            self._storage.insert_track(track)
        self._storage.commit()

        # ── Build indexes ──────────────────────────────────────────────────────
        self._indexer.build(frames)
        searcher = Searcher(self._storage, self._indexer)

        # ── Build summarizer ───────────────────────────────────────────────────
        summarizer = Summarizer(
            frames=frames,
            events=result.events,
            alerts=result.alerts,
            tracks=self._tracker.all_tracks,
            chunk_summaries=self._context.chunk_summaries,
        )
        result.searcher = searcher
        result.summarizer = summarizer

        # ── Build agent state ──────────────────────────────────────────────────
        state = AgentState()
        state.frames = frames
        state.events = result.events
        state.alerts = result.alerts
        state.tracks = self._tracker.all_tracks
        state.searcher = searcher
        state.summarizer = summarizer
        result.agent_state = state

        t_elapsed = time.perf_counter() - t_start
        fps = len(frames) / t_elapsed if t_elapsed > 0 else 0
        result.stats = {
            "total_frames": len(frames),
            "total_events": len(result.events),
            "total_alerts": len(result.alerts),
            "unique_tracks": len(self._tracker.all_tracks),
            "elapsed_seconds": round(t_elapsed, 3),
            "fps": round(fps, 1),
            **self._ingestion.stats,
        }
        logger.info(
            "Pipeline complete: %d frames in %.3fs (%.1f fps), %d events, %d alerts",
            len(frames), t_elapsed, fps, len(result.events), len(result.alerts),
        )
        return result

    def close(self) -> None:
        self._storage.close()
        self._event_logger.close()
        self._alert_engine.close()
