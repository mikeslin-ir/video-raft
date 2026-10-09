#!/usr/bin/env bash
# CPU-only preparation; shares training's sampling settings and cache.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
PYTHON_BIN="${PYTHON_BIN:-/home/ccchu/miniconda3/envs/video-raft/bin/python}"
exec "$PYTHON_BIN" -u "$REPO_DIR/scripts/cache_videos.py" \
  --data "${DATA_PATH:-/data2/ccchu/dataset/LVBench/data/answer_only/all.jsonl}" \
  --split train \
  --evidence-pool "${EVIDENCE_POOL:-/data2/ccchu/dataset/LVBench/data/evidence_pool.jsonl}" \
  --video-fps "${VIDEO_FPS:-1}" \
  --video-max-frames "${VIDEO_MAX_FRAMES:-6}" \
  --video-max-pixels "${VIDEO_MAX_PIXELS:-131072}" \
  --video-cache-dir "${VIDEO_CACHE_DIR:-${REPO_DIR}/cache}" \
  --workers "${CACHE_WORKERS:-2}" \
  "$@"
