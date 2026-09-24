import numpy as np
import pytest
from conftest import KeywordEncoder

from video_raft.build import BuildConfig, iter_eval_examples, iter_train_examples, video_split
from video_raft.data import load_lvbench, split_options
from video_raft.metrics import evidence_prf, recall_at_k, summarize
from video_raft.prompt import build_example, parse_output
from video_raft.retrieval import EmbeddingRetriever, top_k


def test_split_options():
    stem, opts = split_options("Q?\n(A) x y\n(B) z")
    assert stem == "Q?" and opts == ["A. x y", "B. z"]


def test_load_lvbench(lvbench_meta):
    samples, durations = load_lvbench(lvbench_meta)
    assert durations == {"q01CUy_gwdU": 480.0}
    s = samples[0]
    assert s.uid == "115" and s.answer == "C" and len(s.options) == 4
    assert s.gold_spans[0].start == 172 and s.gold_spans[0].end == 188
    assert samples[1].answer == "A"


def test_prompt_and_parse(lvbench_meta, clips):
    s = load_lvbench(lvbench_meta)[0][0]
    ex = build_example(s, clips[3:8], {clips[5].clip_id}, rng=np.random.default_rng(0))
    assert len(ex.gold_labels) == 1
    assert ex.target.startswith(f"Relevant Evidence: {ex.gold_labels[0]}")
    assert ex.target.endswith("Answer: C")
    assert "[E1 |" in ex.prompt and "C. She picks up" in ex.prompt
    parsed = parse_output(ex.target)
    assert parsed["evidence"] == ex.gold_labels and parsed["answer"] == "C"


def test_gold_absent_target(lvbench_meta, clips):
    s = load_lvbench(lvbench_meta)[0][0]
    ex = build_example(s, clips[:3], {clips[5].clip_id}, shuffle=False)
    assert "Relevant Evidence: NONE" in ex.target and "INSUFFICIENT" in ex.target
    assert parse_output(ex.target)["insufficient"]


def test_metrics():
    assert evidence_prf(["E1", "E2"], ["E2", "E3"]) == pytest.approx((0.5, 0.5, 0.5))
    assert evidence_prf([], []) == (1.0, 1.0, 1.0)
    assert recall_at_k(["a", "b", "c"], ["c"], 2) == 0.0


def test_summarize():
    s = summarize([{"correct": 1, "f1": 1.0, "k": 4}, {"correct": 0, "f1": 0.0, "k": 8}], "k")
    assert s["overall"]["accuracy"] == 0.5 and s["by_k"]["8"]["accuracy"] == 0.0


def test_end_to_end_build(lvbench_meta, clips):
    samples, _ = load_lvbench(lvbench_meta)
    clips[5].caption = "woman in red collides with man"
    clips[9].caption = "second collision man woman"
    retriever = EmbeddingRetriever(KeywordEncoder(["woman", "red", "collides", "collision", "man"]))
    assert top_k(retriever, "woman red collides", clips, 1)[0][0].clip_id == clips[5].clip_id

    pool = {"q01CUy_gwdU": clips}
    cfg = BuildConfig(negative_strategy="temporal+retriever", num_candidates=6, eval_top_k=4)
    train = list(iter_train_examples(samples, pool, retriever, cfg))
    assert len(train) == 2
    for ex in train:
        assert len(ex.clip_ids) == 6 and ex.gold_labels
    evals = list(iter_eval_examples(samples, pool, retriever, cfg))
    assert all(len(ex.clip_ids) == 4 for ex in evals)
    assert video_split("q01CUy_gwdU") in {"train", "test"}
