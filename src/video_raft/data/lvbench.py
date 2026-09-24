"""LVBench loader (proposal §11.2).

Source: ``video_info.meta.jsonl`` from https://github.com/THUDM/LVBench. Inspect the file
yourself: each line is one video with a list of QA items; questions embed their options inline
and each item has a ``time_reference`` giving the supporting interval.
"""

from __future__ import annotations

from pathlib import Path

from video_raft.schema import QASample


def split_options(question: str) -> tuple[str, list[str]]:
    """Split a question with inline options into ``(stem, ["A. ...", "B. ...", ...])``."""
    # TODO(student, Week 1): implement.
    raise NotImplementedError


def load_lvbench(meta_path: str | Path) -> tuple[list[QASample], dict[str, float]]:
    """Return QA samples (with ``gold_spans`` from ``time_reference``) and a
    ``video_id -> duration_seconds`` map. Answers should be normalized to a bare letter."""
    # TODO(student, Week 1): implement.
    raise NotImplementedError
