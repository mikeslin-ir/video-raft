#!/usr/bin/env bash
# From this directory: bash infer_qwen3_vl_8b.sh
# Uses the video-raft environment directly; no conda activation needed.
# Edit the settings below, or override them with environment variables/CLI flags.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
PYTHON_BIN="${PYTHON_BIN:-/home/ccchu/miniconda3/envs/video-raft/bin/python}"
GPUS="${GPUS:-0,2,3}"  # Use "0", "1", or "0,1".
BATCH_SIZE="${BATCH_SIZE:-1}"
DATA_PATH="${DATA_PATH:-/data2/ccchu/dataset/LVBench/data/answer_only/all.jsonl}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
EVIDENCE_POOL="${EVIDENCE_POOL:-/data2/ccchu/dataset/LVBench/data/evidence_pool.jsonl}"
VIDEO_FPS="${VIDEO_FPS:-1}"
VIDEO_MAX_FRAMES="${VIDEO_MAX_FRAMES:-6}"
VIDEO_MAX_PIXELS="${VIDEO_MAX_PIXELS:-131072}"
RUN_NAME="${RUN_NAME:-default}"  # Edit here, set RUN_NAME, or pass --run-name.
source "$SCRIPT_DIR/run_name.bash"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/outputs/eval_result/qwen3_vl_8b_${RUN_NAME}}"

exec "$PYTHON_BIN" -u "$REPO_DIR/scripts/evaluate.py" \
  --backend video \
  --evidence-pool "$EVIDENCE_POOL" \
  --video-fps "$VIDEO_FPS" \
  --video-max-frames "$VIDEO_MAX_FRAMES" \
  --video-max-pixels "$VIDEO_MAX_PIXELS" \
  --data "$DATA_PATH" \
  --split test \
  --gpus "$GPUS" \
  --model "$MODEL_PATH" \
  --mode answer-only \
  --expected-evidence 8 \
  --evidence-order shuffled \
  --seed 42 \
  --batch-size "$BATCH_SIZE" \
  --max-input-tokens 32768 \
  --constrained-decoding \
  --out "$OUTPUT_DIR" \
  --run-name "$RUN_NAME" \
  "$@"
