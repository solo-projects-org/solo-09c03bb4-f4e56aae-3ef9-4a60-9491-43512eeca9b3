#!/usr/bin/env bash
# Run the test suite. Dependencies live in ./.pylibs (dev) with fallback to
# ./vendor plus an ambient pytest.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"
PYTHONPATH="$DIR/.pylibs:$DIR${PYTHONPATH:+:$PYTHONPATH}" \
  exec python3 -m pytest tests/ "$@"
