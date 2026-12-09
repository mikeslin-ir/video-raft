#!/usr/bin/env bash
# Authenticate the original inventory evidence without inspecting archived outcomes.
set -eu
cd "$(dirname "$0")"
exec /home/ccchu/miniconda3/envs/video-raft/bin/python -B t2_integrity.py after
