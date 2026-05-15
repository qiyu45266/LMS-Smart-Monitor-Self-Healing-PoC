#!/usr/bin/env bash
# One experimental round: 5 min healthy → 2 min fault → 2 min cooldown.
#
# Usage:
#   F=mem bash scripts/run_round.sh           # default 120 s mem fault
#   F=cpu D=90 bash scripts/run_round.sh
#   F=none bash scripts/run_round.sh          # healthy round (no fault)
set -euo pipefail

cd "$(dirname "$0")/.."

F=${F:-mem}                              # fault class: mem | cpu | io | none
D=${D:-120}                              # fault duration (s)
HEALTHY_PRE=${HEALTHY_PRE:-300}
COOLDOWN=${COOLDOWN:-120}
USERS=${USERS:-50}

ROUND_ID=$(date +%Y%m%d_%H%M%S)_${F}
echo "==> round=$ROUND_ID  fault=$F  duration=${D}s"

mkdir -p results/raw

# Start collector (background)
.venv/bin/python collector/scrape.py \
    --out "results/raw/metrics_${ROUND_ID}.parquet" \
    --round "$ROUND_ID" &
CPID=$!

# Start load (background, runs the whole round)
TOTAL=$((HEALTHY_PRE + D + COOLDOWN))
.venv/bin/locust -f load/locustfile.py --headless \
    -u "$USERS" -r 5 -t "${TOTAL}s" \
    --csv "results/raw/load_${ROUND_ID}" \
    --host=http://localhost:8080 \
    --only-summary > "results/raw/locust_${ROUND_ID}.log" 2>&1 &
LPID=$!

# Wait for healthy baseline window
sleep "$HEALTHY_PRE"

# Inject fault (blocks for D + a couple of seconds)
FAULT_START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
if [[ "$F" != "none" ]]; then
  .venv/bin/python chaos/faults.py "$F" --duration "$D" || true
fi
FAULT_END=$(date -u +%Y-%m-%dT%H:%M:%SZ)

# Cooldown
sleep "$COOLDOWN"

# Stop child processes
kill "$CPID" "$LPID" 2>/dev/null || true
wait "$CPID" "$LPID" 2>/dev/null || true

# Persist manifest used by dataset/build.py
cat > "results/raw/round_${ROUND_ID}.json" <<EOF
{
  "round_id": "$ROUND_ID",
  "fault": "$F",
  "fault_start": "$FAULT_START",
  "fault_end":   "$FAULT_END",
  "duration":    $D,
  "users":       $USERS
}
EOF

echo "==> round $ROUND_ID done (fault=$F)"
