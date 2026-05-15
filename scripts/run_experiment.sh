#!/usr/bin/env bash
# Run a 10-round experimental protocol:
#   3 healthy rounds, 4 mem-fault rounds, 3 cpu-fault rounds
# Total runtime ≈ 90 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."

ORDER=(none none none mem mem mem mem cpu cpu cpu)

for i in "${!ORDER[@]}"; do
  F=${ORDER[$i]}
  echo ""
  echo "############################################################"
  echo "##  round $((i+1))/${#ORDER[@]}  fault=$F"
  echo "############################################################"
  F=$F bash scripts/run_round.sh
done

echo ""
echo "==> All ${#ORDER[@]} rounds complete."
echo "    Next: make train && make report"
