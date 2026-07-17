#!/bin/bash
# Re-index a directory of OEM manuals: stages the PDFs into data/raw/ (the location
# ingest/build_index.py reads from) and runs the existing ingestion pipeline.
#
# Runs on the host (not inside Docker) so embedding can use Apple Silicon MPS
# acceleration (config.EMBED_DEVICE); the resulting ./storage is picked up by the
# running cortex-api container via its volume mount, no container restart needed.
#
# Usage: scripts/reindex.sh /path/to/documents
set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: $0 /path/to/documents" >&2
    exit 1
fi

SRC_DIR="$1"
if [ ! -d "$SRC_DIR" ]; then
    echo "Error: '$SRC_DIR' is not a directory" >&2
    exit 1
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="$PROJECT_DIR/data/raw"
mkdir -p "$RAW_DIR"

echo "Copying PDFs from '$SRC_DIR' into $RAW_DIR ..."
find "$SRC_DIR" -maxdepth 1 -iname '*.pdf' -exec cp -v {} "$RAW_DIR/" \;

cd "$PROJECT_DIR"
if [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="python3"
fi

echo "Running ingestion pipeline ($PYTHON -m ingest.build_index) ..."
"$PYTHON" -m ingest.build_index

echo "Re-index complete."
