import numpy as np
import pytest

from video_raft.negatives import (
    NegativeContext,
    random_negatives,
    retriever_negatives,
    sample_negatives,
    semantic_negatives,
    temporal_hardness,
    temporal_negatives,
)

GOLD = {"q01CUy_gwdU_clip_0005", "q01CUy_gwdU_clip_0006"}


@pytest.fixture
def ctx(clips):
    scores = np.linspace(0, 1, len(clips))  # later clips score higher
    retrieved = [clips[i].clip_id for i in (15, 5, 9, 6, 2)]
    return NegativeContext(clips=clips, gold_ids=GOLD, scores=scores, retrieved_ids=retrieved)


def test_no_sampler_returns_gold(ctx):
    rng = np.random.default_rng(0)
    for fn in (random_negatives, temporal_negatives, semantic_negatives, retriever_negatives):
        negs = fn(ctx, 5, rng)
        assert not set(negs) & GOLD
        assert len(negs) == len(set(negs))


def test_temporal_hardness(ctx):
    h = temporal_hardness(ctx, sigma=60.0)
    assert h.shape == (len(ctx.clips),)
    assert h[5] == pytest.approx(1.0) and h[6] == pytest.approx(1.0)
    assert h[7] == pytest.approx(np.exp(-30 / 60)) and h[0] == pytest.approx(np.exp(-150 / 60))


def test_temporal_deterministic_picks_neighbors(ctx):
    negs = temporal_negatives(ctx, 2, np.random.default_rng(0), stochastic=False)
    assert set(negs) == {"q01CUy_gwdU_clip_0004", "q01CUy_gwdU_clip_0007"}


def test_semantic_min_gap(ctx):
    negs = semantic_negatives(ctx, 3, np.random.default_rng(0), min_gap=0)
    assert negs == [f"q01CUy_gwdU_clip_{i:04d}" for i in (15, 14, 13)]
    # clip_0007 center (225) is 30s from clip_0006 center (195): excluded by min_gap=45
    far = semantic_negatives(ctx, 20, np.random.default_rng(0), min_gap=45)
    assert "q01CUy_gwdU_clip_0007" not in far and "q01CUy_gwdU_clip_0004" not in far


def test_retriever_is_topk_minus_gold_in_rank_order(ctx):
    negs = retriever_negatives(ctx, 10, np.random.default_rng(0))
    assert negs == [f"q01CUy_gwdU_clip_{i:04d}" for i in (15, 9, 2)]


def test_mixture_fills_budget_and_is_disjoint(ctx):
    negs = sample_negatives("temporal+retriever", ctx, 8, np.random.default_rng(0))
    assert len(negs) == 8 and len(set(negs)) == 8 and not set(negs) & GOLD


def test_unknown_strategy(ctx):
    with pytest.raises(ValueError):
        sample_negatives("bogus", ctx, 3, np.random.default_rng(0))
