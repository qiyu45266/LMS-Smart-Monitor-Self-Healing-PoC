"""
Minimal MAPE-K self-healing agent for the LMS PoC.

  Monitor   — `docker stats` pull @ 1 Hz (see collector/scrape.py)
  Analyze   — RandomForest failure-probability over a 60 s window
  Plan      — rule table keyed on the fastest-rising metric
  Execute   — `docker exec` corrective action on the right container
  Knowledge — JSONL log at results/mape_k.jsonl

The agent is conservative: actions are rate-limited by COOLDOWN, and only
fire when the predicted probability stays above THRESHOLD for HOLD ticks.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time
from datetime import datetime

# Make sibling packages importable when running `python agent/mape_k.py`
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from collector.scrape import FEATURES, sample as sample_metrics  # noqa: E402
from model.predictor import FailurePredictor  # noqa: E402

THRESHOLD = 0.65       # probability gate
HOLD = 5               # consecutive ticks above threshold before acting
COOLDOWN = 60          # seconds between actions
LOG_PATH = ROOT / "results" / "mape_k.jsonl"


ACTION_TABLE: dict[str, tuple[str, list[str]]] = {
    # feature name → (container, command)
    "moodle_mem":  ("lms_moodle",  ["bash", "-lc", "pkill -f 'python3' || true; echo cleared_mem_squatters"]),
    "moodle_cpu":  ("lms_moodle",  ["bash", "-lc", "pkill -f 'while True: pass' || true; echo killed_cpu_burners"]),
    "moodle_net":  ("lms_moodle",  ["bash", "-lc", "apachectl -k graceful 2>/dev/null || nginx -s reload 2>/dev/null || true"]),
    "mariadb_cpu": ("lms_mariadb", ["bash", "-lc", "mysql -uroot -prootpass -e 'FLUSH HOSTS; FLUSH TABLES;' 2>/dev/null || true"]),
    "mariadb_mem": ("lms_mariadb", ["bash", "-lc", "mysql -uroot -prootpass -e 'FLUSH TABLES; FLUSH STATUS;' 2>/dev/null || true"]),
    "redis_mem":   ("lms_redis",   ["redis-cli", "FLUSHDB"]),
}


def execute_action(feature: str) -> dict:
    container, cmd = ACTION_TABLE[feature]
    full = ["docker", "exec", container] + cmd
    try:
        out = subprocess.run(full, capture_output=True, text=True, timeout=10)
        return {
            "feature": feature,
            "container": container,
            "rc": out.returncode,
            "stdout": out.stdout.strip()[:200],
            "stderr": out.stderr.strip()[:200],
        }
    except Exception as exc:
        return {"feature": feature, "container": container, "error": str(exc)}


def main() -> None:
    predictor = FailurePredictor()
    print(f"[agent] features={predictor.features}  window={predictor.window}s  "
          f"threshold={THRESHOLD}  hold={HOLD}  cooldown={COOLDOWN}s")

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = LOG_PATH.open("a")
    above = 0
    last_action_ts = 0.0

    while True:
        t = time.time()
        metrics = sample_metrics()
        predictor.update(metrics)
        rec = {"ts": datetime.utcnow().isoformat(timespec="seconds") + "Z"}

        if predictor.ready():
            prob, slope = predictor.predict()
            rec["prob"] = round(prob, 3)
            top = max(slope, key=slope.get) if slope else None
            rec["top_feature"] = top

            if prob >= THRESHOLD:
                above += 1
            else:
                above = 0

            if above >= HOLD and (t - last_action_ts) > COOLDOWN and top in ACTION_TABLE:
                result = execute_action(top)
                rec["action"] = result
                last_action_ts = t
                above = 0
                print(f"[HEAL] prob={prob:.2f}  top={top}  rc={result.get('rc')}")
        else:
            rec["bootstrapping"] = f"{len(predictor.buf)}/{predictor.window}"

        log.write(json.dumps(rec) + "\n")
        log.flush()
        time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[agent] stopped")
