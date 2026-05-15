"""
1 Hz metric collector. Uses `docker stats` directly (no cAdvisor/Prom)
because cAdvisor under Colima does not enrich metrics with docker labels.

Public API used elsewhere:
  FEATURES   list[str] of metric column names
  sample()   dict[str, float]   — one tick of the 6 channels
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re
import signal
import subprocess
import sys
import time
from typing import Dict, List

import pandas as pd

CONTAINERS = ("lms_moodle", "lms_mariadb", "lms_redis")

# Channels exposed to the rest of the pipeline. Names must match what
# dataset/build.py and model/predictor.py expect.
FEATURES: List[str] = [
    "moodle_cpu", "moodle_mem", "moodle_net",
    "mariadb_cpu", "mariadb_mem", "redis_mem",
]

# Container → field → output column mapping.
_OUT_MAP = {
    ("lms_moodle",  "cpu"): "moodle_cpu",
    ("lms_moodle",  "mem"): "moodle_mem",
    ("lms_moodle",  "net"): "moodle_net",
    ("lms_mariadb", "cpu"): "mariadb_cpu",
    ("lms_mariadb", "mem"): "mariadb_mem",
    ("lms_redis",   "mem"): "redis_mem",
}

_SIZE_RE = re.compile(r"^\s*([0-9.]+)\s*([KMGTP]?i?B)?\s*$", re.IGNORECASE)
_UNIT = {
    "B": 1.0, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12, "PB": 1e15,
    "KIB": 1024.0, "MIB": 1024.0**2, "GIB": 1024.0**3, "TIB": 1024.0**4,
}


def _parse_size(s: str) -> float:
    m = _SIZE_RE.match(s or "")
    if not m:
        return float("nan")
    val = float(m.group(1))
    unit = (m.group(2) or "B").upper()
    return val * _UNIT.get(unit, 1.0)


def sample() -> Dict[str, float]:
    """One tick of metrics for all configured containers. Returns dict[FEATURE]→float."""
    out = {f: 0.0 for f in FEATURES}
    try:
        raw = subprocess.check_output(
            ["docker", "stats", "--no-stream", "--format", "{{json .}}", *CONTAINERS],
            text=True, timeout=5,
        )
    except subprocess.CalledProcessError:
        return out
    except subprocess.TimeoutExpired:
        return out

    for line in raw.strip().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        name = row.get("Name", "")
        if name not in CONTAINERS:
            continue

        # CPU percent: "1.09%" → 1.09
        try:
            cpu = float(row["CPUPerc"].rstrip("%"))
        except (KeyError, ValueError):
            cpu = float("nan")

        # MemUsage: "237.8MiB / 2GiB" → 237.8 MiB
        mem_str = (row.get("MemUsage", "") or "").split("/")[0].strip()
        mem = _parse_size(mem_str)

        # NetIO: "84.2MB / 23.6MB" → rx (first field, cumulative bytes)
        net_str = (row.get("NetIO", "") or "").split("/")[0].strip()
        net = _parse_size(net_str)

        for field, value in (("cpu", cpu), ("mem", mem), ("net", net)):
            col = _OUT_MAP.get((name, field))
            if col is not None:
                out[col] = value
    return out


# ---------------------------------------------------------------------------
# CLI: dump 1 Hz samples to a parquet file for a round
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--round", default="unknown")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []

    def flush(*_):
        if rows:
            pd.DataFrame(rows).to_parquet(out_path, index=False)
            print(f"[scrape] wrote {len(rows)} rows → {out_path}")
        sys.exit(0)

    signal.signal(signal.SIGINT, flush)
    signal.signal(signal.SIGTERM, flush)

    print(f"[scrape] start round={args.round} out={out_path}")
    while True:
        t0 = time.time()
        ts = dt.datetime.utcnow()
        row: dict = {"ts": ts, "round": args.round, **sample()}
        rows.append(row)
        # docker stats already blocks ~1 s; back off to a steady 1 Hz
        dt_loop = time.time() - t0
        if dt_loop < 1.0:
            time.sleep(1.0 - dt_loop)


if __name__ == "__main__":
    main()
