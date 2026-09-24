"""Evaluate a base or Video-RAFT model on a fixed retriever Top-K test set (proposal §13-§14).

Example:
    python scripts/evaluate.py --data data/raft/lvbench_temporal_retriever/test.jsonl \
        --model Qwen/Qwen2.5-7B-Instruct --adapter checkpoints/lvbench_temporal_retriever \
        --out outputs/lvbench_temporal_retriever
"""

from __future__ import annotations

import argparse


def generate(args):
    """Greedy decoding on every test prompt; save raw outputs."""
    raise NotImplementedError


def score(predictions, args):
    """QA accuracy, evidence precision / recall / F1, Recall@K, broken down by negative type,
    distractor count and gold present / absent; plus evidence tokens, latency and cost."""
    raise NotImplementedError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", help="LoRA adapter (omit for the base model)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    predictions = generate(args)
    score(predictions, args)


if __name__ == "__main__":
    main()
