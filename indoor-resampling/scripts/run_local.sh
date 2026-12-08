#!/usr/bin/env bash
# Run the API locally without Docker, using the vendored runtime dependencies.
# Requires Python 3.11 on PATH.
#
# Persistence is off by default; set COORDINATOR_DB to a file path to keep
# shard-coordination state across restarts (the compose image sets it to
# /data/frames.json).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"
PYTHONPATH="$DIR/vendor${PYTHONPATH:+:$PYTHONPATH}" \
  exec python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000 "$@"
