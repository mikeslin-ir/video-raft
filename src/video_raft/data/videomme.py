"""Video-MME (long subset) loader (proposal Section 11.3, Weeks 11-12).

Video-MME has no question-level evidence spans, so it is used for evaluation only: samples
have empty ``gold_spans`` and evidence metrics are not reported, only QA accuracy.
"""

from __future__ import annotations

from pathlib import Path

from video_raft.schema import QASample


def load_videomme_long(path: str | Path) -> tuple[list[QASample], dict[str, float]]:
    """Return long-duration QA samples and a ``video_id -> duration_seconds`` map."""
    # TODO(student, Week 11): implement.
    raise NotImplementedError
