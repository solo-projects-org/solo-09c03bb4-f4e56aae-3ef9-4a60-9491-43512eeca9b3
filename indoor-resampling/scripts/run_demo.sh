#!/usr/bin/env bash
# Fire the full demo sequence against a running API (default localhost:8000).
#
# Usage:
#   ./scripts/run_demo.sh [BASE_URL]
#
# Works against the docker-compose service or the local uvicorn dev server.
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8000}"
ENDPOINT="$BASE_URL/api/resampling/check"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/examples"

post() {
  local file="$1" title="$2"
  echo
  echo "=============================================================="
  echo "== $title"
  echo "== request file: examples/$file"
  echo "=============================================================="
  curl -sS -X POST "$ENDPOINT" \
    -H 'Content-Type: application/json' \
    --data-binary "@$DIR/$file" \
  | python3 -m json.tool
}

echo "Target service: $BASE_URL"
curl -sS "$BASE_URL/health" | python3 -m json.tool

post 1_equal_weight_no_prefix.json   "1) Equal-weight interleaved corridors, no prefix (baseline)"
post 2_one_draw_reported_p0.json     "2) One extra draw reported: parent p0 (conditional miss -> 1)"
post 3_one_draw_reported_p1.json     "3) One extra draw reported: parent p1 (conditional miss -> 0)"
post 4_prefix_conflict.json          "4) Prefix that cannot be replayed (first conflict only)"
post 5_shift_plus_1000.json          "5) Same case with every log weight +1000 (identical verdict)"
post 6_shift_minus_1000.json         "6) Same case with every log weight -1000 (identical verdict)"
