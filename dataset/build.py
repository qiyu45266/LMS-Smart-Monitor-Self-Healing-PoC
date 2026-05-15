"""
Build sliding-window dataset from raw round parquets + fault manifest.

Labels:
  y = 1  if any fault occurs within the next HORIZON seconds
  y = 0  otherwise

Lead-time for true positives is recorded so we can report Precision/Recall
@ lead-time distribution in eval_report.py.
"""
from __future__ import annotations

import glob
import json
import pathlib
from typing import List

import os

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "dataset.npz"

# Tick-based, NOT seconds. With docker stats blocking ~1s, real cadence is
# ~0.5 Hz, so WINDOW=60 ticks ≈ 120 s of wall-clock context.
WINDOW = int(os.environ.get("LMS_WINDOW", 60))
HORIZON = int(os.environ.get("LMS_HORIZON", 60))

FEATURES = [
    "moodle_cpu", "moodle_mem", "moodle_net",
    "mariadb_cpu", "mariadb_mem", "redis_mem",
]


def load_fault_intervals() -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp, str]]]:
    """Return {round_id: [(start_ts, end_ts, fault_name), ...]}."""
    log = RAW / "fault_log.jsonl"
    intervals: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, str]]] = {}
    if not log.exists():
        print(f"[dataset] WARNING: {log} not found — assuming no faults")
        return intervals

    # round id is encoded into the round manifest written by run_round.sh
    manifests = sorted(RAW.glob("round_*.json"))
    for mp in manifests:
        m = json.loads(mp.read_text())
        rid = m["round_id"]
        if "fault_start" in m and "fault_end" in m:
            intervals.setdefault(rid, []).append(
                (pd.Timestamp(m["fault_start"]), pd.Timestamp(m["fault_end"]), m["fault"])
            )
    return intervals


def load_round_frames() -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for f in sorted(RAW.glob("metrics_*.parquet")):
        df = pd.read_parquet(f).sort_values("ts").reset_index(drop=True)
        if "round" not in df.columns:
            df["round"] = f.stem
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        frames.append(df)
    if not frames:
        raise RuntimeError("No metric parquets found. Run experiments first.")
    return pd.concat(frames, ignore_index=True)


def label_rows(df: pd.DataFrame, intervals: dict) -> pd.DataFrame:
    df["is_fault"] = 0
    for rid, ivs in intervals.items():
        mask = df["round"] == rid
        for fs, fe, _ in ivs:
            df.loc[mask & (df["ts"] >= fs) & (df["ts"] < fe), "is_fault"] = 1
    return df


def build_windows(df: pd.DataFrame):
    X: list[np.ndarray] = []
    y: list[int] = []
    lead: list[int] = []
    for rid, g in df.groupby("round"):
        g = g.reset_index(drop=True)
        vals = g[FEATURES].values
        flags = g["is_fault"].values
        for i in range(WINDOW, len(g) - HORIZON):
            win = vals[i - WINDOW:i]
            future = flags[i:i + HORIZON]
            label = int(future.max() > 0)
            if label == 1:
                lead_t = int(np.argmax(future))  # seconds until first fault tick
            else:
                lead_t = -1
            X.append(win)
            y.append(label)
            lead.append(lead_t)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64), np.array(lead, dtype=np.int64)


def windowed_features(X: np.ndarray) -> np.ndarray:
    """Aggregate a (N, T, F) tensor into (N, F * 6) hand-crafted features."""
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    max_ = X.max(axis=1)
    last = X[:, -1, :]
    first = X[:, 0, :]
    delta = last - first
    slope = (X[:, -10:, :].mean(axis=1) - X[:, :10, :].mean(axis=1))
    return np.concatenate([mean, std, max_, last, delta, slope], axis=1)


def main() -> None:
    intervals = load_fault_intervals()
    df = load_round_frames()
    df[FEATURES] = df[FEATURES].ffill().fillna(0.0)
    df = label_rows(df, intervals)

    mu = df[FEATURES].mean().values
    sd = df[FEATURES].std().replace(0, 1).values
    df[FEATURES] = (df[FEATURES] - mu) / sd

    X, y, lead = build_windows(df)
    if len(X) == 0:
        per_round = df.groupby("round").size().to_dict()
        raise SystemExit(
            f"[dataset] No windows produced. Each round needs ≥ "
            f"{WINDOW + HORIZON} samples (WINDOW={WINDOW} + HORIZON={HORIZON}); "
            f"got {per_round}. Run longer rounds, or override with "
            f"LMS_WINDOW=... LMS_HORIZON=... env vars."
        )
    Xf = windowed_features(X)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        X=X, Xf=Xf, y=y, lead=lead,
        mu=mu, sd=sd, features=np.array(FEATURES),
    )
    pos_rate = float(y.mean()) if len(y) else 0.0
    print(
        f"[dataset] rounds={df['round'].nunique()}  rows={len(df)}  "
        f"windows={len(y)}  pos_rate={pos_rate:.3f}  → {OUT}"
    )


if __name__ == "__main__":
    main()
