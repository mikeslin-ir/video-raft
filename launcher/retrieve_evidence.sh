#!/usr/bin/env bash
# One JPEG-artifact pipeline, two retrieval algorithms.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
PYTHON_BIN="${PYTHON_BIN:-/home/ccchu/miniconda3/envs/video-raft/bin/python}"
DATASET="${DATASET:-cgbench}"
RETRIEVER="${RETRIEVER:-simple}"
FORWARD_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --retriever|--dataset)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      if [[ "$1" == "--retriever" ]]; then RETRIEVER="$2"; else DATASET="$2"; fi
      shift 2 ;;
    --retriever=*) RETRIEVER="${1#*=}"; shift ;;
    --dataset=*) DATASET="${1#*=}"; shift ;;
    *) FORWARD_ARGS+=("$1"); shift ;;
  esac
done
case "$DATASET" in
  cgbench) DATA_ROOT=/data1/ccchu/dataset/CG-Bench ;;
  lvbench) DATA_ROOT=/data2/ccchu/dataset/LVBench ;;
  *) echo "dataset must be cgbench or lvbench" >&2; exit 2 ;;
esac
[[ "$RETRIEVER" == simple || "$RETRIEVER" == merit ]] || {
  echo "retriever must be simple or merit" >&2; exit 2;
}
EVIDENCE_DIR="${REPO_DIR}/outputs/${DATASET}/${RETRIEVER}_frames"
if [[ "$RETRIEVER" == merit ]]; then EVIDENCE_DIR="${REPO_DIR}/outputs/${DATASET}/merit/merit_frames"; fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "$PYTHON_BIN" -u "$REPO_DIR/scripts/construct_evidence.py" \
  --dataset "$DATASET" --retriever "$RETRIEVER" \
  --data-dir "${DATA_DIR:-${DATA_ROOT}/data}" \
  --memory-dir "${MEMORY_DIR:-${DATA_ROOT}/merit-data}" \
  --out "${OUT:-${EVIDENCE_DIR}}" \
  "${FORWARD_ARGS[@]}"
