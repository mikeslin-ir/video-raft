"""Evaluation metrics (proposal §14)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any


def evidence_prf(selected: Iterable[str], gold: Iterable[str]) -> tuple[float, float, float]:
    """Evidence precision, recall and F1. Define (and document) the empty-set edge cases."""
    # TODO(student, Week 1): implement.
    raise NotImplementedError


def recall_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    """Per-question Recall@K: 1.0 if any gold clip is in the Top-K, else 0.0."""
    # TODO(student, Week 1): implement.
    raise NotImplementedError


def summarize(records: Sequence[dict[str, Any]], group_key: str | None = None) -> dict[str, Any]:
    """Aggregate per-question records (keys ``correct``, ``precision``, ``recall``, ``f1``).

    Returns ``{"overall": {"n", "accuracy", "evidence_precision", ...}}``, plus
    ``"by_<group_key>": {str(value): {...}}`` when ``group_key`` is given (e.g. negative type,
    number of candidates).
    """
    # TODO(student, Week 2): implement.
    raise NotImplementedError
