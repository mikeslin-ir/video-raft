"""LoRA SFT of a 7B-scale LLM on Video-RAFT JSONL (proposal §10, §17).

Input rows are produced by ``scripts/build_raft_data.py`` (see ``Example.to_dict``).

Example:
    accelerate launch scripts/train_lora.py \
        --train data/raft/lvbench_temporal_retriever/train.jsonl \
        --model Qwen/Qwen2.5-7B-Instruct \
        --out checkpoints/lvbench_temporal_retriever
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--evidence-loss-weight", type=float, default=0.0,
                    help="lambda in L = L_answer + lambda * L_evidence (optional, §10)")
    args = ap.parse_args()

    # TODO(student, Week 2): implement.
    # - Loss only on target tokens (mask the prompt).
    # - Log the config and seed; save the adapter and tokenizer to --out.
    # - (optional, Week 4) explicit per-clip evidence loss when --evidence-loss-weight > 0.
    raise NotImplementedError(args)


if __name__ == "__main__":
    main()
