"""EgoLifeQA loader (proposal Section 11.1, Weeks 5-6).

EgoLife videos are multi-day egocentric recordings; evidence is a (day, timestamp) such as
``Day 1, 11:46:59.050``. Map this to a single global timeline (e.g. seconds since the start of
Day 1, or one "video" per day) consistently with how the evidence pool is segmented, and
document the choice.
"""

from __future__ import annotations

from pathlib import Path

from video_raft.schema import QASample


def load_egolifeqa(path: str | Path) -> tuple[list[QASample], dict[str, float]]:
    """Return QA samples and a ``video_id -> duration_seconds`` map.

    Point-in-time evidence has no span: decide on a window around it (e.g. ±15 s) when
    building ``QASample.gold_spans``, and study the sensitivity to that choice.
    """
    # TODO(student, Week 5): implement.
    raise NotImplementedError
