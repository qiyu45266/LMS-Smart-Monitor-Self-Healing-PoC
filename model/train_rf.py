"""
Random Forest baseline failure predictor.

Why RF and not LSTM in the MVD:
  - Trains in seconds on the windowed-feature representation.
  - Robust to small datasets (10 rounds × ~500 s = a few thousand windows).
  - Honest baseline against which the thesis-time DL monitor will be compared.

The thesis-time replacement is STAR Lab's deep monitor; see
docs/thesis_mapping.md.
"""
from __future__ import annotations

import json
import pathlib

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "dataset.npz"
MODEL = ROOT / "results" / "rf.joblib"
METRICS = ROOT / "results" / "rf_metrics.json"


def evaluate(model: RandomForestClassifier, X, y, lead) -> dict:
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(y, prob)
    except Exception:
        auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    tp_idx = (pred == 1) & (y == 1)
    mean_lead = float(np.mean(lead[tp_idx])) if tp_idx.any() else float("nan")
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "roc_auc": float(auc),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "mean_lead_time_s": mean_lead,
        "pos_rate": float(y.mean()),
    }


def main() -> None:
    if not DATA.exists():
        raise SystemExit(f"Run dataset/build.py first ({DATA} missing)")

    d = np.load(DATA, allow_pickle=True)
    Xf, y, lead = d["Xf"], d["y"], d["lead"]
    print(f"[train] windows={len(y)}  features={Xf.shape[1]}  pos_rate={y.mean():.3f}")

    # 5-fold stratified CV for a fairer score on a small dataset
    if len(y) >= 50 and y.sum() >= 5 and (len(y) - y.sum()) >= 5:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_metrics: list[dict] = []
        for tr, te in skf.split(Xf, y):
            m = RandomForestClassifier(
                n_estimators=300, max_depth=None, n_jobs=-1,
                class_weight="balanced", random_state=42,
            )
            m.fit(Xf[tr], y[tr])
            cv_metrics.append(evaluate(m, Xf[te], y[te], lead[te]))
        agg = {
            k: float(np.nanmean([cm[k] for cm in cv_metrics]))
            for k in ("precision", "recall", "f1", "roc_auc", "mean_lead_time_s")
        }
        agg["n_windows"] = int(len(y))
        agg["pos_rate"] = float(y.mean())
        agg["folds"] = len(cv_metrics)
        print("[train] 5-fold CV:", json.dumps(agg, indent=2))
    else:
        agg = {"warning": "Not enough data for CV — train more rounds."}

    # Final fit on the full dataset (used at inference time by the agent)
    model = RandomForestClassifier(
        n_estimators=400, max_depth=None, n_jobs=-1,
        class_weight="balanced", random_state=42,
    )
    model.fit(Xf, y)

    # Recover the window length actually used to build the dataset. The
    # raw windows have shape (N, T, F); T is the tick window.
    window_len = int(d["X"].shape[1]) if d["X"].ndim == 3 and len(d["X"]) else 60

    joblib.dump(
        {
            "model": model,
            "features": list(d["features"]),
            "mu": d["mu"], "sd": d["sd"],
            "window": window_len,
        },
        MODEL,
    )
    METRICS.write_text(json.dumps(agg, indent=2))
    print(f"[train] saved {MODEL}  metrics → {METRICS}")


if __name__ == "__main__":
    main()
