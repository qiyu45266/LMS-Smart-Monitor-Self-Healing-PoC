"""Inference wrapper. Used by agent/mape_k.py."""
from __future__ import annotations

import pathlib
from collections import deque
from typing import Deque

import joblib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "results" / "rf.joblib"


def _hand_features(arr: np.ndarray) -> np.ndarray:
    """arr: (T, F) → (1, F*6)"""
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    max_ = arr.max(axis=0)
    last = arr[-1]
    delta = last - arr[0]
    slope = arr[-10:].mean(axis=0) - arr[:10].mean(axis=0)
    return np.concatenate([mean, std, max_, last, delta, slope])[None, :]


class FailurePredictor:
    def __init__(self, path: pathlib.Path = MODEL_PATH):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run `make train` first")
        d = joblib.load(path)
        self.model = d["model"]
        self.features: list[str] = list(d["features"])
        self.mu = np.asarray(d["mu"], dtype=np.float32)
        self.sd = np.asarray(d["sd"], dtype=np.float32)
        self.sd_safe = np.where(self.sd == 0, 1, self.sd)
        self.window = int(d["window"])
        self.buf: Deque[np.ndarray] = deque(maxlen=self.window)

    def update(self, sample: dict) -> None:
        v = np.array([sample.get(f, 0.0) for f in self.features], dtype=np.float32)
        v = (v - self.mu) / self.sd_safe
        self.buf.append(v)

    def ready(self) -> bool:
        return len(self.buf) == self.window

    def predict(self) -> tuple[float, dict[str, float]]:
        """Return (failure_probability, per-feature slope dict for root-cause hint)."""
        if not self.ready():
            return 0.0, {}
        win = np.stack(self.buf)
        Xf = _hand_features(win)
        prob = float(self.model.predict_proba(Xf)[0, 1])
        slope_vec = win[-10:].mean(axis=0) - win[:10].mean(axis=0)
        slope = {f: float(slope_vec[i]) for i, f in enumerate(self.features)}
        return prob, slope
