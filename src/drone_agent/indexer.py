"""
Frame indexer: builds structured + semantic indexes for fast retrieval.

Layer 1 – Structured: SQLite (via storage.py)
Layer 2 – Semantic: sentence-transformers + FAISS/numpy (TF-IDF fallback)
Layer 3 – Hybrid: combine structured filter + semantic ranking
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any, Optional

from drone_agent.config import get_config
from drone_agent.models import FrameRecord

logger = logging.getLogger(__name__)


# ── Semantic backend detection ─────────────────────────────────────────────────

def _try_import_sbert():
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        return SentenceTransformer
    except ImportError:
        return None


def _try_import_faiss():
    try:
        import faiss  # type: ignore[import-not-found]
        return faiss
    except ImportError:
        return None


class TFIDFIndex:
    """TF-IDF based semantic index (uses scikit-learn if available, else pure-Python)."""

    def __init__(self) -> None:
        self._frame_ids: list[int] = []
        self._descriptions: list[str] = []
        self._matrix = None
        self._vectorizer = None
        self._cosine_sim = None
        self._pure_vecs: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            self._vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
            self._cosine_sim = cosine_similarity
        except ImportError:
            pass

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def build(self, frames: list[FrameRecord]) -> None:
        self._frame_ids = [f.frame_id for f in frames]
        self._descriptions = [f.description or "" for f in frames]
        if self._vectorizer is not None:
            if any(self._descriptions):
                self._matrix = self._vectorizer.fit_transform(self._descriptions)
        else:
            # Pure-Python TF-IDF fallback (zero external ML deps, ideal for serverless)
            docs = [self._tokenize(d) for d in self._descriptions]
            n_docs = max(len(docs), 1)
            df: Counter[str] = Counter()
            for tokens in docs:
                df.update(set(tokens))
            self._idf = {t: math.log((n_docs + 1) / (c + 1)) + 1.0 for t, c in df.items()}
            self._pure_vecs = []
            for tokens in docs:
                tf = Counter(tokens)
                vec = {t: (cnt / max(len(tokens), 1)) * self._idf.get(t, 1.0) for t, cnt in tf.items()}
                norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
                self._pure_vecs.append({t: v / norm for t, v in vec.items()})
        logger.info("TF-IDF index built: %d documents", len(frames))

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """Return (frame_id, score) pairs."""
        if self._vectorizer is not None:
            if self._matrix is None:
                return []
            q_vec = self._vectorizer.transform([query])
            scores = self._cosine_sim(q_vec, self._matrix).flatten()
            top_indices = scores.argsort()[::-1][:top_k]
            return [(self._frame_ids[i], float(scores[i])) for i in top_indices if scores[i] > 0]

        if not self._pure_vecs:
            return []
        q_tokens = self._tokenize(query)
        q_tf = Counter(q_tokens)
        q_vec = {t: (cnt / max(len(q_tokens), 1)) * self._idf.get(t, 1.0) for t, cnt in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_unit = {t: v / q_norm for t, v in q_vec.items()}
        scored = []
        for idx, d_vec in enumerate(self._pure_vecs):
            sim = sum(q_unit[t] * d_vec.get(t, 0.0) for t in q_unit)
            if sim > 0:
                scored.append((self._frame_ids[idx], float(sim)))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]


class SBERTIndex:
    """sentence-transformers + numpy cosine similarity index."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        SentenceTransformer = _try_import_sbert()
        if not SentenceTransformer:
            raise ImportError("sentence-transformers not installed")
        self._model = SentenceTransformer(model_name)
        self._embeddings: Optional[np.ndarray] = None
        self._frame_ids: list[int] = []

    def build(self, frames: list[FrameRecord]) -> None:
        if not frames:
            self._frame_ids = []
            self._embeddings = None
            return
        self._frame_ids = [f.frame_id for f in frames]
        texts = [f.description or "" for f in frames]
        self._embeddings = self._model.encode(texts, show_progress_bar=False)
        logger.info("SBERT index built: %d embeddings", len(frames))

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        if self._embeddings is None or len(self._embeddings) == 0:
            return []
        import numpy as np
        q_emb = self._model.encode([query])
        # Cosine similarity
        norms = np.linalg.norm(self._embeddings, axis=1, keepdims=True) + 1e-9
        emb_norm = self._embeddings / norms
        q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-9)
        scores = emb_norm @ q_norm.T
        scores = scores.flatten()
        top_indices = scores.argsort()[::-1][:top_k]
        return [(self._frame_ids[i], float(scores[i])) for i in top_indices]


class Indexer:
    """
    Main frame indexer with structured + semantic layers.

    Usage:
        indexer = Indexer()
        indexer.build(frames)
        results = indexer.semantic_search("suspicious person near gate")
    """

    def __init__(self, use_semantic: bool = True, prefer_sbert: bool = True) -> None:
        self._cfg = get_config()
        self._frame_map: dict[int, FrameRecord] = {}
        self._semantic: TFIDFIndex | SBERTIndex | None = None
        self._use_semantic = use_semantic
        self._prefer_sbert = prefer_sbert

    def build(self, frames: list[FrameRecord]) -> None:
        """Build all indexes from a list of processed frames."""
        self._frame_map = {f.frame_id: f for f in frames}

        if not self._use_semantic:
            return

        # Try SBERT first, fall back to TF-IDF
        SentenceTransformer = _try_import_sbert() if self._prefer_sbert else None
        if SentenceTransformer:
            try:
                idx = SBERTIndex(self._cfg.embed_model)
                idx.build(frames)
                self._semantic = idx
                logger.info("Using SBERT semantic index.")
                return
            except Exception as e:
                logger.warning("SBERT index build failed: %s. Falling back to TF-IDF.", e)

        idx = TFIDFIndex()
        idx.build(frames)
        self._semantic = idx
        logger.info("Using TF-IDF semantic index.")

    def semantic_search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return top-k frames matching the query semantically."""
        if not self._semantic:
            return []
        pairs = self._semantic.search(query, top_k=top_k)
        results = []
        for frame_id, score in pairs:
            frame = self._frame_map.get(frame_id)
            if frame:
                results.append({
                    "frame_id": frame.frame_id,
                    "timestamp": frame.timestamp,
                    "zone": frame.zone,
                    "description": frame.description,
                    "score": round(score, 4),
                })
        return results

    def hybrid_search(
        self,
        query: str,
        obj_type: Optional[str] = None,
        zone: Optional[str] = None,
        from_time: Optional[str] = None,
        to_time: Optional[str] = None,
        top_k: int = 10,
    ) -> list[dict]:
        """
        Hybrid retrieval: apply structured filters first, then rank semantically.
        """
        # Step 1: structural filter
        candidates = list(self._frame_map.values())
        if obj_type:
            candidates = [
                f for f in candidates
                if any(o.type.value == obj_type.lower() for o in f.objects)
            ]
        if zone:
            candidates = [f for f in candidates if f.zone == zone.lower().replace(" ", "_")]
        if from_time:
            def _m(ts):
                try:
                    h, m = map(int, ts.split(":")); return h * 60 + m
                except: return 0
            lo = _m(from_time)
            hi = _m(to_time) if to_time else 1439
            candidates = [f for f in candidates if lo <= _m(f.timestamp) <= hi]

        if not candidates:
            return []

        # Step 2: semantic ranking on candidates
        if self._semantic and len(candidates) > 1:
            texts = [f.description or "" for f in candidates]
            # Reuse the index's model for ranking
            if isinstance(self._semantic, SBERTIndex) and self._semantic._model:
                import numpy as np

                q_emb = self._semantic._model.encode([query])
                c_emb = self._semantic._model.encode(texts, show_progress_bar=False)
                norms = np.linalg.norm(c_emb, axis=1, keepdims=True) + 1e-9
                c_norm = c_emb / norms
                q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-9)
                scores = (c_norm @ q_norm.T).flatten()
                pairs = sorted(zip(candidates, scores), key=lambda x: -x[1])
                return [
                    {"frame_id": f.frame_id, "timestamp": f.timestamp, "zone": f.zone,
                     "description": f.description, "score": round(float(s), 4)}
                    for f, s in pairs[:top_k]
                ]
            elif isinstance(self._semantic, TFIDFIndex):
                candidate_index = TFIDFIndex()
                candidate_index.build(candidates)
                candidate_map = {frame.frame_id: frame for frame in candidates}
                pairs = candidate_index.search(query, top_k=top_k)
                if pairs:
                    return [
                        {
                            "frame_id": frame.frame_id,
                            "timestamp": frame.timestamp,
                            "zone": frame.zone,
                            "description": frame.description,
                            "score": round(score, 4),
                        }
                        for frame_id, score in pairs
                        if (frame := candidate_map.get(frame_id)) is not None
                    ]

        # Fallback: return candidates in time order
        candidates.sort(key=lambda f: f.timestamp)
        return [
            {"frame_id": f.frame_id, "timestamp": f.timestamp, "zone": f.zone,
             "description": f.description, "score": 1.0}
            for f in candidates[:top_k]
        ]
