"""Stage A + data construction: evidence pool, retrieval, hard negatives, train/test JSONL.

Proposal §5-§9. Example:
    python scripts/prepare_data.py --dataset lvbench --data-dir data/lvbench \
        --negatives temporal+retriever --out data/raft/lvbench_temporal_retriever
"""

from __future__ import annotations

import argparse


def build_evidence_pool(args):
    """§5: split each video into fixed-length clips with timestamps, captions and ASR."""
    raise NotImplementedError


def load_questions(args):
    """§11: load QA samples with gold temporal evidence; split train/test by video."""
    raise NotImplementedError


def map_gold_evidence(samples, pool, args):
    """§7: mark clips overlapping the annotated supporting interval as gold."""
    raise NotImplementedError


def retrieve(samples, pool, args):
    """§6: Top-K candidates per question (simple embedding retriever or MERIT)."""
    raise NotImplementedError


def sample_negatives(samples, pool, retrieved, args):
    """§8: random / temporal / semantic / retriever-aware hard negatives."""
    raise NotImplementedError


def write_examples(samples, pool, retrieved, negatives, args):
    """§9: train = gold + negatives (shuffled); test = retriever Top-K (same for all models)."""
    raise NotImplementedError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="lvbench", choices=["lvbench", "egolifeqa", "videomme"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--clip-len", type=float, default=30.0)
    ap.add_argument("--retriever", default="embedding", choices=["embedding", "merit"])
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--negatives", default="temporal+retriever",
                    help="random | temporal | semantic | retriever, or a '+' mixture")
    ap.add_argument("--num-candidates", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pool = build_evidence_pool(args)
    samples = load_questions(args)
    map_gold_evidence(samples, pool, args)
    retrieved = retrieve(samples, pool, args)
    negatives = sample_negatives(samples, pool, retrieved, args)
    write_examples(samples, pool, retrieved, negatives, args)


if __name__ == "__main__":
    main()
