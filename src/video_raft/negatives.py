"""Hard-negative construction for Video-RAFT (proposal §8).

All samplers work on one video's clips and share the signature
``(ctx, n, rng, exclude=..., **kwargs) -> list[str]``. They must never return gold clips or
clips in ``exclude``, must return at most ``n`` unique IDs, and must draw randomness only from
``rng``. ``random_negatives`` is a worked example.

Acceptance tests: ``pytest tests/test_negatives.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from video_raft.schema import Clip

STRATEGIES = ("random", "temporal", "semantic", "retriever", "combined")


@dataclass
class NegativeContext:
    clips: list[Clip]
    gold_ids: set[str]
    scores: np.ndarray | None = None
    """Retriever similarity per clip, aligned with ``clips``."""
    retrieved_ids: list[str] = field(default_factory=list)
    """Actual test-time retriever Top-K in rank order."""


def random_negatives(ctx: NegativeContext, n: int, rng: np.random.Generator,
                     exclude: set[str] = frozenset()) -> list[str]:
    """§8.1: uniform non-gold clips from the same video."""
    pool = [c.clip_id for c in ctx.clips if c.clip_id not in ctx.gold_ids | set(exclude)]
    return [pool[i] for i in rng.permutation(len(pool))[:n]]


def temporal_hardness(ctx: NegativeContext, sigma: float = 60.0) -> np.ndarray:
    """§8.2: h_temp(e_i) = exp(-|t_i - t_G| / sigma), one value per clip in ``ctx.clips``."""
    # TODO(student, Week 2): implement.
    raise NotImplementedError


def temporal_negatives(ctx: NegativeContext, n: int, rng: np.random.Generator,
                       exclude: set[str] = frozenset(), sigma: float = 60.0,
                       stochastic: bool = True) -> list[str]:
    """§8.2: non-gold clips near gold evidence in time. With ``stochastic=False`` return the
    nearest clips first; otherwise sample so that nearer clips are more likely."""
    # TODO(student, Week 2): implement.
    raise NotImplementedError


def semantic_hardness(ctx: NegativeContext) -> np.ndarray:
    """§8.3: h_sem(e_i) = sim(f(q), g(e_i)), from ``ctx.scores``."""
    # TODO(student, Week 3): implement.
    raise NotImplementedError


def semantic_negatives(ctx: NegativeContext, n: int, rng: np.random.Generator,
                       exclude: set[str] = frozenset(), min_gap: float = 0.0) -> list[str]:
    """§8.3: highest-similarity non-gold clips. ``min_gap`` (seconds) excludes clips too close
    in time to gold, so semantic and temporal negatives can be ablated separately."""
    # TODO(student, Week 3): implement.
    raise NotImplementedError


def retriever_hardness(ctx: NegativeContext) -> np.ndarray:
    """§8.5: h_ret(e_i) from the clip's rank in ``ctx.retrieved_ids`` (0 outside Top-K)."""
    # TODO(student, Week 3): implement.
    raise NotImplementedError


def retriever_negatives(ctx: NegativeContext, n: int, rng: np.random.Generator,
                        exclude: set[str] = frozenset()) -> list[str]:
    """§8.4: H_ret = C_K \\ G, in retriever rank order."""
    # TODO(student, Week 3): implement.
    raise NotImplementedError


def combined_negatives(ctx: NegativeContext, n: int, rng: np.random.Generator,
                       exclude: set[str] = frozenset(), alpha: float = 1.0, beta: float = 1.0,
                       gamma: float = 1.0) -> list[str]:
    """§8.5: rank by h = alpha*h_sem + beta*h_temp + gamma*h_ret."""
    # TODO(student, Week 4, optional): implement.
    raise NotImplementedError


def sample_negatives(strategy: str, ctx: NegativeContext, n: int, rng: np.random.Generator,
                     **kwargs) -> list[str]:
    """Dispatch to a sampler by name. Must also support ``+`` mixtures such as
    ``"temporal+retriever"`` (Experiment 1) and always return exactly ``n`` negatives when the
    video has enough non-gold clips. Raise ``ValueError`` for unknown strategies."""
    # TODO(student, Week 2): implement.
    raise NotImplementedError
