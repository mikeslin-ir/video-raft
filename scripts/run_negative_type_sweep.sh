#!/usr/bin/env bash
# Experiment 1: negative type. Builds data, trains, and evaluates one LoRA per strategy
# on the same retriever Top-K test set.
set -euo pipefail

CONFIG=${CONFIG:-configs/lvbench_prototype.yaml}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}

python scripts/build_raft_data.py --config "$CONFIG" \
  --override answer_only=true out_dir=data/raft/lvbench_answer_only
python scripts/evaluate.py --data data/raft/lvbench_answer_only/test.jsonl \
  --model "$MODEL" --out outputs/lvbench_base

run() {
  local name=$1; shift
  python scripts/build_raft_data.py --config "$CONFIG" --override out_dir=data/raft/lvbench_$name "$@"
  accelerate launch scripts/train_lora.py --train data/raft/lvbench_$name/train.jsonl \
    --model "$MODEL" --out checkpoints/lvbench_$name
  python scripts/evaluate.py --data data/raft/lvbench_$name/test.jsonl \
    --model "$MODEL" --adapter checkpoints/lvbench_$name --out outputs/lvbench_$name
}

run answer_only_sft answer_only=true negative_strategy=random
run random negative_strategy=random
run semantic negative_strategy=semantic
run temporal negative_strategy=temporal
run retriever negative_strategy=retriever
run temporal_retriever negative_strategy=temporal+retriever
