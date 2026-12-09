#!/usr/bin/env bash
# Prepare LVBench question/evidence exports from existing JPEGs and captions.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/retrieve_evidence.sh" --dataset lvbench --retriever simple "$@"
