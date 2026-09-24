"""Stage B training: Video-RAFT student with LoRA SFT (proposal §10, §17).

Example:
    accelerate launch scripts/train.py --train data/raft/lvbench_temporal_retriever/train.jsonl \
        --model Qwen/Qwen2.5-7B-Instruct --out checkpoints/lvbench_temporal_retriever
"""

from __future__ import annotations

import argparse


def load_model(args):
    """7B-scale LLM + LoRA adapters."""
    raise NotImplementedError


def load_dataset(args, tokenizer):
    """Prompt = question + candidate evidence + options; loss only on the target
    (``Relevant Evidence: ...`` / optional rationale / ``Answer: ...``)."""
    raise NotImplementedError


def train(model, dataset, args):
    """L = L_answer + lambda * L_evidence (§10)."""
    raise NotImplementedError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--output-format", default="evidence",
                    choices=["answer", "evidence", "evidence+rationale"])
    ap.add_argument("--evidence-loss-weight", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, tokenizer = load_model(args)
    dataset = load_dataset(args, tokenizer)
    train(model, dataset, args)


if __name__ == "__main__":
    main()
