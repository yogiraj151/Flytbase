"""
Search layer: unified query API over structured (SQLite) + semantic indexes.
"""
from __future__ import annotations

import logging
from typing import Optional

from drone_agent.indexer import Indexer
from drone_agent.storage import Storage

logger = logging.getLogger(__name__)


class Searcher:
    """
    Unified search interface combining SQLite structured queries
    and semantic/hybrid index queries.
    """

    def __init__(self, storage: Storage, indexer: Indexer) -> None:
        self._storage = storage
        self._indexer = indexer

    # ── Structured queries ─────────────────────────────────────────────────────

    def query_by_time(self, from_time: str, to_time: str) -> list[dict]:
        """Query frames by time range."""
        rows = self._storage.query_frames_by_time(from_time, to_time)
        return [dict(r) for r in rows]

    def query_by_object(
        self,
        obj_type: Optional[str] = None,
        color: Optional[str] = None,
        make_model: Optional[str] = None,
        zone: Optional[str] = None,
    ) -> list[dict]:
        """Query detected objects with structured filters."""
        rows = self._storage.query_objects_by_filter(obj_type, color, make_model, zone)
        return [dict(r) for r in rows]

    def get_alerts(
        self,
        severity: Optional[str] = None,
        rule_id: Optional[str] = None,
    ) -> list[dict]:
        """Get alerts with optional filters."""
        if severity:
            rows = self._storage.query_alerts_by_severity(severity.upper())
        else:
            rows = self._storage.query_all_alerts()
        return [dict(r) for r in rows]

    # ── Semantic queries ───────────────────────────────────────────────────────

    def semantic_search(self, query: str, top_k: int = 5) -> list[dict]:
        """Semantic similarity search over frame descriptions."""
        return self._indexer.semantic_search(query, top_k=top_k)

    # ── Hybrid query ───────────────────────────────────────────────────────────

    def hybrid_search(
        self,
        query: str,
        obj_type: Optional[str] = None,
        zone: Optional[str] = None,
        from_time: Optional[str] = None,
        to_time: Optional[str] = None,
        top_k: int = 10,
    ) -> list[dict]:
        """Combined structured filter + semantic ranking."""
        return self._indexer.hybrid_search(
            query, obj_type=obj_type, zone=zone,
            from_time=from_time, to_time=to_time, top_k=top_k,
        )
