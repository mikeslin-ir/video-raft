#!/usr/bin/env bash
# Single node, one DDP worker per selected GPU. No conda activation needed.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
PYTHON_BIN="${PYTHON_BIN:-/home/ccchu/miniconda3/envs/video-raft/bin/python}"
GPUS="${GPUS:-2,3}"
DATA_PATH="${DATA_PATH:-/data2/ccchu/dataset/LVBench/data/answer_only/all.jsonl}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-8B}"
TRAIN_MODE="${TRAIN_MODE:-answer-only}"
EVIDENCE_LOSS_WEIGHT="${EVIDENCE_LOSS_WEIGHT:-1.0}"
RUN_NAME="${RUN_NAME:-default}"  # Edit here, set RUN_NAME, or pass --run-name.
source "$SCRIPT_DIR/run_name.bash"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/outputs/ckpt/qwen3_8b_sft_${RUN_NAME}}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
MAX_LENGTH="${MAX_LENGTH:-16384}"
REPORT_TO="${REPORT_TO:-wandb}"
export WANDB_PROJECT="${WANDB_PROJECT:-video-raft}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_LOG_MODEL="${WANDB_LOG_MODEL:-false}"
exec "$PYTHON_BIN" -u "$REPO_DIR/scripts/train.py" \
  --train "$DATA_PATH" \
  --split train \
  --model "$MODEL_PATH" \
  --mode "$TRAIN_MODE" \
  --evidence-loss-weight "$EVIDENCE_LOSS_WEIGHT" \
  --gpus "$GPUS" \
  --out "$OUTPUT_DIR" \
  --epochs 6 \
  --learning-rate 1e-5 \
  --lr-scheduler cosine \
  --warmup-ratio 0 \
  --lora-rank 64 \
  --lora-alpha 128 \
  --lora-dropout 0.05 \
  --batch-size "$BATCH_SIZE" \
  --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
  --max-length "$MAX_LENGTH" \
  --precision bf16 \
  --evidence-order shuffled \
  --seed 42 \
  --report-to "$REPORT_TO" \
  "$@" \
  --run-name "qwen3_8b_sft_${RUN_NAME}"
