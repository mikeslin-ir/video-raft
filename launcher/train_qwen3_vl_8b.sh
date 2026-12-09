#!/usr/bin/env bash
# Single node, one DDP worker per selected GPU. No conda activation needed.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
PYTHON_BIN="${PYTHON_BIN:-/home/ccchu/miniconda3/envs/video-raft/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
DATASET="${DATASET:-cgbench}"
RETRIEVER="${RETRIEVER:-simple}"
[[ "$RETRIEVER" == simple || "$RETRIEVER" == merit ]] || { echo "invalid RETRIEVER" >&2; exit 2; }
EVIDENCE_DIR="${REPO_DIR}/outputs/${DATASET}/${RETRIEVER}_frames"
if [[ "$RETRIEVER" == merit ]]; then EVIDENCE_DIR="${REPO_DIR}/outputs/${DATASET}/merit/merit_frames"; fi
DATA_PATH="${DATA_PATH:-${EVIDENCE_DIR}/all.jsonl}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
IMAGE_MAX_PIXELS="${IMAGE_MAX_PIXELS:-131072}"
FRAME_LAYOUT="${FRAME_LAYOUT:-images}" # video pairs adjacent saved JPEGs per clip.
TRAIN_MODE="${TRAIN_MODE:-answer-only}"
RUN_NAME="${RUN_NAME:-${DATASET}_${RETRIEVER}_answer_only}"  # Edit here, set RUN_NAME, or pass --run-name.
source "$SCRIPT_DIR/run_name.bash"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/outputs/${DATASET}/ckpt/qwen3_vl_8b_sft_${RUN_NAME}}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
MAX_LENGTH="${MAX_LENGTH:-32768}"
REPORT_TO="${REPORT_TO:-wandb}"
export WANDB_PROJECT="${WANDB_PROJECT:-video-raft}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_LOG_MODEL="${WANDB_LOG_MODEL:-false}"
exec "$PYTHON_BIN" -u "$REPO_DIR/scripts/train.py" \
  --backend frames \
  --frame-layout "$FRAME_LAYOUT" \
  --image-max-pixels "$IMAGE_MAX_PIXELS" \
  --train "$DATA_PATH" \
  --split train \
  --model "$MODEL_PATH" \
  --mode "$TRAIN_MODE" \
  --out "$OUTPUT_DIR" \
  --epochs "${EPOCHS:-1}" \
  --learning-rate "${LEARNING_RATE:-2e-5}" \
  --lr-scheduler cosine \
  --warmup-ratio "${WARMUP_RATIO:-0.03}" \
  --lora-rank 64 \
  --lora-alpha 128 \
  --lora-dropout 0.05 \
  --batch-size "$BATCH_SIZE" \
  --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
  --max-length "$MAX_LENGTH" \
  --precision bf16 \
  --evidence-order retrieval \
  --seed 42 \
  --logging-steps "${LOGGING_STEPS:-10}" \
  --report-to "$REPORT_TO" \
  "$@" \
  --run-name "qwen3_vl_8b_sft_${RUN_NAME}"
