#!/usr/bin/env bash
# Block until Moodle responds with HTTP 200 on /login/index.php.
# First boot of bitnami/moodle:4.3 takes 90–150 s as it installs the DB.
set -euo pipefail

URL="http://localhost:8080/login/index.php"
MAX_WAIT=600
START=$(date +%s)

echo "[wait] polling $URL (max ${MAX_WAIT}s)..."
while true; do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" "$URL" || echo "000")
  ELAPSED=$(( $(date +%s) - START ))
  if [[ "$CODE" == "200" ]]; then
    echo "[wait] Moodle is up after ${ELAPSED}s (HTTP 200)"
    exit 0
  fi
  if (( ELAPSED > MAX_WAIT )); then
    echo "[wait] timeout after ${ELAPSED}s (last HTTP $CODE)"
    docker compose -f infra/docker-compose.yml -p lms logs --tail=50 moodle || true
    exit 1
  fi
  printf "  ... %3ds HTTP=%s\n" "$ELAPSED" "$CODE"
  sleep 5
done
