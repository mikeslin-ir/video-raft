#!/usr/bin/env bash
# From this directory: bash infer_qwen3_8b.sh
# Uses the video-raft environment directly; no conda activation needed.
# Edit the settings below, or override them with environment variables/CLI flags.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
PYTHON_BIN="${PYTHON_BIN:-/home/ccchu/miniconda3/envs/video-raft/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"  # Use "0", "1", or "0,1".
BATCH_SIZE="${BATCH_SIZE:-1}"
DATASET="${DATASET:-cgbench}"
RETRIEVER="${RETRIEVER:-simple}"
DATA_PATH="${DATA_PATH:-${REPO_DIR}/outputs/${DATASET}/${RETRIEVER}_frames/all.jsonl}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-8B}"
RUN_NAME="${RUN_NAME:-default}"  # Edit here, set RUN_NAME, or pass --run-name.
source "$SCRIPT_DIR/run_name.bash"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/outputs/eval_result/qwen3_8b_base_test_${RUN_NAME}}"

exec "$PYTHON_BIN" -u "$REPO_DIR/scripts/evaluate.py" \
  --data "$DATA_PATH" \
  --split test \
  --model "$MODEL_PATH" \
  --mode answer-only \
  --evidence-order shuffled \
  --seed 42 \
  --batch-size "$BATCH_SIZE" \
  --max-input-tokens 16384 \
  --constrained-decoding \
  --out "$OUTPUT_DIR" \
  --run-name "$RUN_NAME" \
  "$@"
