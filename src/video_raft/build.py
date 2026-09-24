"""Build Video-RAFT training and evaluation examples from QA samples and an evidence pool."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from video_raft.evidence_pool import EvidencePool
from video_raft.prompt import Example
from video_raft.retrieval import Retriever
from video_raft.schema import QASample


def video_split(video_id: str, test_frac: float = 0.3, seed: int = 0) -> str:
    """Deterministic video-level split so no video appears in both train and test."""
    h = int(hashlib.sha1(f"{seed}:{video_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_frac else "train"


@dataclass
class BuildConfig:
    negative_strategy: str = "temporal+retriever"
    """One of random / temporal / semantic / retriever / combined, or a ``+`` mixture."""
    answer_only: bool = False
    num_candidates: int | list[int] = 8
    """Total clips shown per training example; a list is sampled per example (vary K)."""
    retriever_top_k: int = 16
    """Size of the retriever Top-K used for retriever-aware negatives."""
    eval_top_k: int = 8
    """Candidates shown at evaluation (always the retriever's Top-K)."""
    max_gold: int = 4
    gold_absent_prob: float = 0.0
    """Probability of dropping all gold clips from a training example (Experiment 4)."""
    iou_threshold: float = 0.3
    min_gold_coverage: float = 0.5
    negative_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    seed: int = 0


def iter_train_examples(samples: list[QASample], pool: EvidencePool, retriever: Retriever,
                        cfg: BuildConfig) -> Iterator[Example]:
    """Yield one training example per usable sample: gold clips + negatives (proposal §8-9).

    Requirements (see ``tests/test_pipeline.py::test_end_to_end_build``):
    - Skip samples without a pooled video or without gold clips.
    - Each example shows exactly K clips (``cfg.num_candidates``; if a list, sample one K per
      example) and contains at least one gold clip unless gold is dropped
      (``cfg.gold_absent_prob``, Experiment 4).
    - Negatives come from ``cfg.negative_strategy`` (see ``negatives.py``).
    - Reproducible given ``cfg.seed``.
    """
    # TODO(student, Week 2): implement.
    raise NotImplementedError


def iter_eval_examples(samples: list[QASample], pool: EvidencePool, retriever: Retriever,
                       cfg: BuildConfig) -> Iterator[Example]:
    """Yield one evaluation example per sample whose candidates are the retriever's Top-K
    (``cfg.eval_top_k``).

    Fairness rule (proposal §12): every downstream model must see exactly the same candidates
    in the same order, so the output must be deterministic given ``cfg.seed``.
    """
    # TODO(student, Week 2): implement.
    raise NotImplementedError
