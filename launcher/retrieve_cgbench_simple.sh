#!/usr/bin/env bash
# Convenience alias for the common JPEG retrieval launcher.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/retrieve_evidence.sh" --dataset cgbench --retriever simple "$@"
