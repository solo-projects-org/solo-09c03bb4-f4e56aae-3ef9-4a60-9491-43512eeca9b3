#!/usr/bin/env bash
# Run the API locally without Docker, using the vendored runtime dependencies.
# Requires Python 3.11 on PATH.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"
PYTHONPATH="$DIR/vendor${PYTHONPATH:+:$PYTHONPATH}" \
  exec python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000 "$@"
