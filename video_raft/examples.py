"""Video-RAFT training / evaluation examples: prompt, target and candidate sets (proposal §9)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from video_raft.data import Clip, EvidencePool, QASample
from video_raft.retrieval import Retriever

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
        return {"system": SYSTEM_PROMPT, **asdict(self)}


@dataclass
class BuildConfig:
    negative_strategy: str = "temporal+retriever"
    """One of random / temporal / semantic / retriever / combined, or a ``+`` mixture."""
    answer_only: bool = False
    num_candidates: int | list[int] = 8
    """Clips shown per training example; a list means sample one K per example."""
    retriever_top_k: int = 16
    """Retriever Top-K used for retriever-aware negatives."""
    eval_top_k: int = 8
    """Candidates shown at evaluation (always the retriever's Top-K)."""
    max_gold: int = 4
    gold_absent_prob: float = 0.0
    """Probability of dropping all gold clips from a training example (Experiment 4)."""
    iou_threshold: float = 0.3
    min_gold_coverage: float = 0.5
    negative_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    seed: int = 0


def build_example(sample: QASample, clips: list[Clip], gold_ids: set[str],
                  rng: np.random.Generator | None = None, shuffle: bool = True,
                  answer_only: bool = False) -> Example:
    """Render one QA sample with a candidate set into prompt + target.

    The prompt shows the question, the candidates labeled ``[E1 | MM:SS–MM:SS]`` with their
    text, and the options. The target follows the proposal's minimal output
    (``Relevant Evidence: E2, E4`` / ``Answer: B``), or ``Answer: B`` only if ``answer_only``.
    Gold must not sit at a fixed position, and the gold-absent case (Experiment 4) needs a
    well-defined target. See ``tests/test_examples.py`` for the exact expectations.
    """
    # TODO(student, Week 2): implement.
    raise NotImplementedError


def parse_output(text: str) -> dict[str, Any]:
    """Parse model output into ``{"evidence": ["E2", ...], "answer": "B" | None,
    "insufficient": bool}``. Must be robust to imperfect model formatting."""
    # TODO(student, Week 2): implement.
    raise NotImplementedError


def iter_train_examples(samples: list[QASample], pool: EvidencePool, retriever: Retriever,
                        cfg: BuildConfig) -> Iterator[Example]:
    """One training example per usable sample: gold clips + negatives (§8).

    - Skip samples without a pooled video or without gold clips.
    - Each example shows exactly K clips and contains at least one gold clip unless gold is
      dropped (``cfg.gold_absent_prob``).
    - Negatives come from ``cfg.negative_strategy`` (``negatives.sample_negatives``).
    - Reproducible given ``cfg.seed``.
    """
    # TODO(student, Week 2): implement.
    raise NotImplementedError


def iter_eval_examples(samples: list[QASample], pool: EvidencePool, retriever: Retriever,
                       cfg: BuildConfig) -> Iterator[Example]:
    """One evaluation example per sample; candidates are the retriever's Top-K
    (``cfg.eval_top_k``). Fairness rule (§12): every model sees identical candidates in the
    same order, so the output must be deterministic given ``cfg.seed``."""
    # TODO(student, Week 2): implement.
    raise NotImplementedError
