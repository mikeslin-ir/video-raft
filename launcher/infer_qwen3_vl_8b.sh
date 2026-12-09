#!/usr/bin/env bash
# From this directory: bash infer_qwen3_vl_8b.sh
# Set ENGINE=vllm for answer-only JPEG inference with the local vLLM environment.
# Edit the settings below, or override them with environment variables/CLI flags.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
ENGINE="${ENGINE:-transformers}"
# CLI overrides select the Python environment as well as the evaluator backend.
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  case "${args[i]}" in
    --engine) ENGINE="${args[i+1]:?--engine requires a value}" ;;
    --engine=*) ENGINE="${args[i]#--engine=}" ;;
  esac
done
case "$ENGINE" in
  transformers) PYTHON_BIN="${PYTHON_BIN:-/home/ccchu/miniconda3/envs/video-raft/bin/python}" ;;
  vllm) PYTHON_BIN="${PYTHON_BIN:-/data2/ccchu/envs/vts-vllm-bench/bin/python}" ;;
  *) echo "Unknown engine: $ENGINE" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"  # Override with e.g. CUDA_VISIBLE_DEVICES=0,1.
BATCH_SIZE="${BATCH_SIZE:-1}"
DATASET="${DATASET:-lvbench}"
RETRIEVER="${RETRIEVER:-simple}"
[[ "$RETRIEVER" == simple || "$RETRIEVER" == merit ]] || { echo "invalid RETRIEVER" >&2; exit 2; }
EVIDENCE_DIR="${REPO_DIR}/outputs/${DATASET}/${RETRIEVER}_frames"
if [[ "$RETRIEVER" == merit ]]; then EVIDENCE_DIR="${REPO_DIR}/outputs/${DATASET}/merit/merit_frames"; fi
DATA_PATH="${DATA_PATH:-${EVIDENCE_DIR}/all.jsonl}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
EVIDENCE_ORDER="${EVIDENCE_ORDER:-retrieval}"
INFERENCE_MODE="${INFERENCE_MODE:-answer-only}"
SPLIT="${SPLIT:-all}"  # all means no split filter; or use train/test.
SPLIT_ARGS=()
if [[ "$SPLIT" != "all" ]]; then
  SPLIT_ARGS=(--split "$SPLIT")
fi
IMAGE_MAX_PIXELS="${IMAGE_MAX_PIXELS:-131072}"
FRAME_LAYOUT="${FRAME_LAYOUT:-images}" # video pairs adjacent saved JPEGs per clip.
RUN_NAME="${RUN_NAME:-${DATASET}_${RETRIEVER}_answer_only}"  # Edit here, set RUN_NAME, or pass --run-name.
source "$SCRIPT_DIR/run_name.bash"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/outputs/${DATASET}/eval/qwen3_vl_8b_${RUN_NAME}}"

exec "$PYTHON_BIN" -u "$REPO_DIR/scripts/evaluate.py" \
  --engine "$ENGINE" \
  --backend frames \
  --frame-layout "$FRAME_LAYOUT" \
  --image-max-pixels "$IMAGE_MAX_PIXELS" \
  --data "$DATA_PATH" \
  "${SPLIT_ARGS[@]}" \
  --model "$MODEL_PATH" \
  --mode "$INFERENCE_MODE" \
  --evidence-order "$EVIDENCE_ORDER" \
  --seed 42 \
  --batch-size "$BATCH_SIZE" \
  --max-input-tokens 32768 \
  --constrained-decoding \
  --out "$OUTPUT_DIR" \
  --run-name "$RUN_NAME" \
  "$@"
