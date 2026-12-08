#!/usr/bin/env bash
# Demonstrate the shard-coordination API against a running service.
#
# Usage:
#   ./scripts/run_shard_demo.sh [BASE_URL]
#
# Sequence (frame 7: shards "heavy" and "light"):
#   1. register the expected shards; query -> missing list
#   2. submit heavy rev0 (dominant weight) and light rev0 -> ESS < 2 -> resample
#   3. resend heavy rev0 unchanged  -> duplicate receipt, still counted once
#   4. submit heavy rev1 (lowered)  -> ESS > 2 -> recommendation flips to false
#   5. query returns revision 1 with the new ESS (the query after the receipt)
#   6. frame 8: every shard offset raised by +1000 (weights unchanged) ->
#      identical ESS and verdict as frame 7's rev1
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8000}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../examples/sharding" && pwd)"

post_json() {
  local method="$1" url="$2" file="${3:-}"
  if [ -n "$file" ]; then
    curl -sS -X "$method" "$url" -H 'Content-Type: application/json' \
      --data-binary "@$DIR/$file"
  else
    curl -sS -X "$method" "$url"
  fi
}

show() {
  echo
  echo "=============================================================="
  echo "== $1"
  echo "=============================================================="
}

show "health"
curl -sS "$BASE_URL/health" | python3 -m json.tool

# Make the demo idempotent: drop the two frames if a previous run left them.
for frame in 7 8; do
  curl -sS -o /dev/null -X DELETE "$BASE_URL/api/frames/$frame" || true
done

show "1. register frame 7 (shards heavy, light)"
post_json PUT "$BASE_URL/api/frames/7/shards" 01_register.json | python3 -m json.tool
show "1b. query before any submit: only the missing list"
post_json GET "$BASE_URL/api/frames/7/ess" | python3 -m json.tool

show "2. submit heavy rev0 (one dominant particle) and light rev0"
post_json PUT "$BASE_URL/api/frames/7/shards/heavy" 02_heavy_rev0.json | python3 -m json.tool
post_json PUT "$BASE_URL/api/frames/7/shards/light" 03_light_rev0.json | python3 -m json.tool
post_json GET "$BASE_URL/api/frames/7/ess" | python3 -m json.tool

show "3. resend heavy rev0 unchanged: duplicate receipt, counted once"
post_json PUT "$BASE_URL/api/frames/7/shards/heavy" 02_heavy_rev0.json | python3 -m json.tool
post_json GET "$BASE_URL/api/frames/7/ess" \
  | python3 -c 'import json,sys; b=json.load(sys.stdin); print("particle_count:", b["particle_count"], "ess:", b["ess"])'

show "4. correction: heavy rev1 lowers the heaviest shard -> ESS > N/2"
post_json PUT "$BASE_URL/api/frames/7/shards/heavy" 04_heavy_rev1.json | python3 -m json.tool
show "4b. query after the receipt uses the corrected revision"
post_json GET "$BASE_URL/api/frames/7/ess" | python3 -m json.tool

show "5. lower revision rejected (409)"
curl -sS -o /dev/null -w 'status=%{http_code}\n' -X PUT \
  "$BASE_URL/api/frames/7/shards/heavy" -H 'Content-Type: application/json' \
  --data-binary '{"revision":0,"particle_ids":["h0","h1"],"log_weights":["0","-3"],"offset":"0"}'

show "6. same revision, different content rejected (409)"
curl -sS -o /dev/null -w 'status=%{http_code}\n' -X PUT \
  "$BASE_URL/api/frames/7/shards/heavy" -H 'Content-Type: application/json' \
  --data-binary '{"revision":1,"particle_ids":["h0","h1"],"log_weights":["-1","-2"],"offset":"0"}'

show "7. uniform +1000 shift of every log weight and offset: identical result"
curl -sS -X PUT "$BASE_URL/api/frames/8/shards" -H 'Content-Type: application/json' \
  --data-binary '{"shards":["heavy","light"]}' >/dev/null
post_json PUT "$BASE_URL/api/frames/8/shards/heavy" 05_heavy_shift_offset1000.json >/dev/null
post_json PUT "$BASE_URL/api/frames/8/shards/light" 06_light_shift_offset1000.json >/dev/null
curl -sS "$BASE_URL/api/frames/8/ess" \
  | python3 -c 'import json,sys; b=json.load(sys.stdin); print("ess_exact:", b["ess_exact"], "| resample_suggested:", b["resample_suggested"])'
post_json GET "$BASE_URL/api/frames/7/ess" \
  | python3 -c 'import json,sys; b=json.load(sys.stdin); print("frame 7 (no shift) ess_exact:", b["ess_exact"], "| resample_suggested:", b["resample_suggested"])'
