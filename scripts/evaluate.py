"""Evaluate a (base or LoRA-tuned) model on a Video-RAFT eval JSONL (proposal §14).

Example:
    python scripts/evaluate.py --data data/raft/lvbench_temporal_retriever/test.jsonl \
        --model Qwen/Qwen2.5-7B-Instruct --adapter checkpoints/lvbench_temporal_retriever \
        --out outputs/lvbench_temporal_retriever
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", help="LoRA adapter directory (omit for the base model)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # TODO(student, Week 2): implement.
    # - Greedy decoding; parse outputs with ``video_raft.examples.parse_output``.
    # - Write per-question predictions to <out>/predictions.jsonl.
    # - Write <out>/summary.json: QA accuracy, evidence P/R/F1, broken down by number of
    #   candidates and gold present/absent (``video_raft.metrics``).
    # - Later (Week 11): evidence tokens, latency and cost.
    raise NotImplementedError(args)


if __name__ == "__main__":
    main()
