"""Retrievers over a single video's evidence pool (proposal §6)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from video_raft.schema import Clip

Encoder = Callable[[Sequence[str]], np.ndarray]


class Retriever(Protocol):
    def score(self, query: str, clips: Sequence[Clip], query_id: str | None = None) -> np.ndarray:
        """Return one relevance score per clip (higher is more relevant)."""
        ...


def top_k(retriever: Retriever, query: str, clips: Sequence[Clip], k: int,
          query_id: str | None = None) -> list[tuple[Clip, float]]:
    scores = retriever.score(query, clips, query_id=query_id)
    order = np.argsort(-scores, kind="stable")[:k]
    return [(clips[i], float(scores[i])) for i in order]


class EmbeddingRetriever:
    """Simple retriever: s_i = sim(f(q), g(e_i)) with a text encoder over ``Clip.text``.

    ``encoder`` maps a list of strings to an ``(n, d)`` array. Avoid re-encoding the same clip
    for every question.
    """

    def __init__(self, encoder: Encoder):
        self.encoder = encoder

    @classmethod
    def from_pretrained(cls, model_name: str, device: str | None = None) -> EmbeddingRetriever:
        """Build from a pretrained embedding model (e.g. via sentence-transformers)."""
        # TODO(student, Week 1): implement.
        raise NotImplementedError

    def score(self, query: str, clips: Sequence[Clip], query_id: str | None = None) -> np.ndarray:
        # TODO(student, Week 1): implement.
        raise NotImplementedError


class PrecomputedRetriever:
    """Scores produced by an external system (e.g. MERIT, proposal §15), looked up by
    ``query_id``. Define the file format and document it."""

    def __init__(self, path: str | Path):
        # TODO(student, Week 7): implement.
        raise NotImplementedError

    def score(self, query: str, clips: Sequence[Clip], query_id: str | None = None) -> np.ndarray:
        # TODO(student, Week 7): implement.
        raise NotImplementedError
