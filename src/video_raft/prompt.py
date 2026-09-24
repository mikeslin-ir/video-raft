"""Training / inference prompt construction (proposal §9)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from video_raft.schema import Clip, QASample

SYSTEM_PROMPT = (
    "You answer questions about a long video using retrieved evidence clips. Some clips are "
    "irrelevant distractors: nearby moments, repeated events, or similar-looking scenes. First "
    "list the clips that actually support the answer, then give the answer letter. If no clip "
    "supports an answer, write 'Relevant Evidence: NONE' and 'Evidence Status: INSUFFICIENT'."
)


@dataclass
class Example:
    uid: str
    prompt: str
    target: str
    labels: list[str]
    """Evidence label (E1, E2, ...) for each presented clip, in presentation order."""
    clip_ids: list[str]
    gold_labels: list[str]
    answer: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "system": SYSTEM_PROMPT,
            "prompt": self.prompt,
            "target": self.target,
            "labels": self.labels,
            "clip_ids": self.clip_ids,
            "gold_labels": self.gold_labels,
            "answer": self.answer,
            "meta": self.meta,
        }


def build_example(
    sample: QASample,
    clips: list[Clip],
    gold_ids: set[str],
    rng: np.random.Generator | None = None,
    shuffle: bool = True,
    answer_only: bool = False,
) -> Example:
    """Render one QA sample with a candidate set into prompt + target (proposal §9).

    The prompt shows the question, the candidates labeled ``[E1 | MM:SS–MM:SS]`` with their
    text, and the options. The target follows the proposal's minimal output
    (``Relevant Evidence: E2, E4`` / ``Answer: B``), or ``Answer: B`` only if ``answer_only``.
    Gold must not sit at a fixed position, and the gold-absent case (Experiment 4) needs a
    well-defined target. See ``tests/test_pipeline.py`` for the exact expectations.
    """
    # TODO(student, Week 2): implement.
    raise NotImplementedError


def parse_output(text: str) -> dict[str, Any]:
    """Parse model output into ``{"evidence": ["E2", ...], "answer": "B" | None,
    "insufficient": bool}``. Must be robust to imperfect model formatting."""
    # TODO(student, Week 2): implement.
    raise NotImplementedError
