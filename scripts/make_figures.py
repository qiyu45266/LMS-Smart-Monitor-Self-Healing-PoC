"""
Generate publication-quality figures for the LMS Smart Monitor PoC.

Outputs (op1/figures/):
  - poc_results.png + .pdf       Main 3-panel attachment for the email.
  - architecture.png             Optional secondary attachment.
  - mape_k_timeline.png          Optional, agent log timeline.

The figures use 5-fold-CV out-of-fold (OOF) probabilities so that every
predicted point on the time-series panel comes from a model that did
NOT see that exact window during training. This is the same evaluation
protocol as `model/train_rf.py` and `results/rf_metrics.json`.

Run:
    .venv/bin/python scripts/make_figures.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from dataset.build import (  # noqa: E402
    FEATURES,
    HORIZON,
    WINDOW,
    label_rows,
    load_fault_intervals,
    load_round_frames,
)

# ----------------------------------------------------------------------
# Visual style
# ----------------------------------------------------------------------

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.5,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)

C_CPU = "#1f77b4"
C_MEM = "#ff7f0e"
C_NET = "#2ca02c"
C_PROB = "#d62728"
C_FAULT = "#9e9e9e"


# ----------------------------------------------------------------------
# Data loading + feature engineering (mirrors dataset/build.py)
# ----------------------------------------------------------------------


def infer_seconds_per_tick() -> float:
    p = next(RAW.glob("metrics_*.parquet"))
    df = pd.read_parquet(p).sort_values("ts")
    dt = pd.to_datetime(df["ts"]).diff().dropna().dt.total_seconds()
    return float(dt.median())


def build_round_indexed_windows(df: pd.DataFrame, window: int, horizon: int):
    X, y, lead, rid_list, tick_idx = [], [], [], [], []
    for rid, g in df.groupby("round"):
        g = g.reset_index(drop=True)
        vals = g[FEATURES].values
        flags = g["is_fault"].values
        for i in range(window, len(g) - horizon):
            X.append(vals[i - window:i])
            future = flags[i:i + horizon]
            label = int(future.max() > 0)
            lead_t = int(np.argmax(future)) if label else -1
            y.append(label)
            lead.append(lead_t)
            rid_list.append(rid)
            tick_idx.append(i)
    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.int64),
        np.array(lead, dtype=np.int64),
        np.array(rid_list),
        np.array(tick_idx),
    )


def hand_features(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    max_ = X.max(axis=1)
    last = X[:, -1, :]
    delta = last - X[:, 0, :]
    slope = X[:, -10:, :].mean(axis=1) - X[:, :10, :].mean(axis=1)
    return np.concatenate([mean, std, max_, last, delta, slope], axis=1)


def load_full() -> dict:
    intervals = load_fault_intervals()
    df = load_round_frames()
    df[FEATURES] = df[FEATURES].ffill().fillna(0.0)
    df = label_rows(df, intervals)

    mu = df[FEATURES].mean().values
    sd = df[FEATURES].std().replace(0, 1).values
    df_norm = df.copy()
    df_norm[FEATURES] = (df_norm[FEATURES] - mu) / sd

    X, y, lead, rid, tick = build_round_indexed_windows(df_norm, WINDOW, HORIZON)
    Xf = hand_features(X)
    return {
        "df_raw": df,
        "df_norm": df_norm,
        "X": X, "Xf": Xf, "y": y, "lead": lead,
        "rid": rid, "tick": tick,
        "mu": mu, "sd": sd, "intervals": intervals,
    }


def oof_probabilities(Xf: np.ndarray, y: np.ndarray) -> np.ndarray:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = RandomForestClassifier(
        n_estimators=400, n_jobs=-1, class_weight="balanced", random_state=42,
    )
    return cross_val_predict(clf, Xf, y, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]


def pick_demo_round(rid: np.ndarray, intervals: dict, df_raw: pd.DataFrame,
                    fault_type: str = "mem") -> str:
    """Pick the cleanest round of `fault_type`. A round is "cleaner" when its
    wall-clock span is closer to the nominal 9 min — protects against rounds
    where the operator paused the experiment mid-collection."""
    cands = [r for r in np.unique(rid)
             if intervals.get(r) and intervals[r][0][2] == fault_type]
    if not cands:
        cands = [r for r in np.unique(rid) if intervals.get(r)]
    if not cands:
        return sorted(np.unique(rid))[0]

    def span(r: str) -> float:
        g = df_raw[df_raw["round"] == r]
        return float((g["ts"].max() - g["ts"].min()).total_seconds())

    cands.sort(key=span)
    return cands[0]


# ======================================================================
# Figure 1 — main 3-panel
# ======================================================================


def figure_main(data: dict, prob_oof: np.ndarray, sec_per_tick: float):
    fig = plt.figure(figsize=(15, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.32)

    # -- Panel A: time series + prediction overlay --
    ax = fig.add_subplot(gs[0, 0])
    rid_pick = pick_demo_round(data["rid"], data["intervals"], data["df_raw"], "mem")
    g = data["df_norm"][data["df_norm"]["round"] == rid_pick].reset_index(drop=True)
    t0 = pd.to_datetime(g["ts"]).iloc[0]
    t = (pd.to_datetime(g["ts"]) - t0).dt.total_seconds().values

    ax.plot(t, g["moodle_cpu"].values, color=C_CPU, lw=1.2, label="moodle CPU (z-score)")
    ax.plot(t, g["moodle_mem"].values, color=C_MEM, lw=1.2, label="moodle MEM (z-score)")
    ax.set_xlabel("time since round start [s]")
    ax.set_ylabel("normalised metric")

    fs, fe, ftype = data["intervals"][rid_pick][0]
    fs_s = (fs - t0).total_seconds()
    fe_s = (fe - t0).total_seconds()
    ax.axvspan(fs_s, fe_s, color=C_FAULT, alpha=0.20, label=f"seeded {ftype}-fault")

    ax2 = ax.twinx()
    mask = data["rid"] == rid_pick
    tick_to_s = data["tick"][mask] * sec_per_tick
    ax2.plot(tick_to_s, prob_oof[mask], color=C_PROB, lw=1.8,
             label="predicted fault prob (OOF)")
    ax2.axhline(0.65, color=C_PROB, ls="--", lw=0.8, alpha=0.7,
                label="action threshold (0.65)")
    ax2.set_ylabel("fault probability", color=C_PROB)
    ax2.tick_params(axis="y", colors=C_PROB)
    ax2.set_ylim(-0.02, 1.05)
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    ax.set_title(
        f"A. {ftype.upper()}-fault round: probability rises before the seeded interval",
        fontsize=10.5, loc="left",
    )
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left",
              fontsize=8.5, frameon=False)

    # -- Panel B: ROC + PR --
    ax = fig.add_subplot(gs[0, 1])
    fpr, tpr, _ = roc_curve(data["y"], prob_oof)
    roc_auc = auc(fpr, tpr)
    prec, rec, _ = precision_recall_curve(data["y"], prob_oof)
    pr_auc = auc(rec, prec)

    ax.plot(fpr, tpr, color=C_CPU, lw=1.7, label=f"ROC  (AUC = {roc_auc:.3f})")
    ax.plot(rec, prec, color=C_MEM, lw=1.7, label=f"PR    (AUC = {pr_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="lightgray", ls="--", lw=0.8)
    ax.set_xlabel("FPR  /  Recall")
    ax.set_ylabel("TPR  /  Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.set_title(f"B. 5-fold stratified CV (n = {len(data['y'])})",
                 fontsize=10.5, loc="left")

    # -- Panel C: Lead-time histogram --
    ax = fig.add_subplot(gs[0, 2])
    pred = (prob_oof >= 0.5).astype(int)
    tp_mask = (pred == 1) & (data["y"] == 1)
    lead_s = data["lead"][tp_mask] * sec_per_tick

    n_bins = max(8, min(25, int(np.sqrt(len(lead_s)))))
    ax.hist(lead_s, bins=n_bins, color=C_PROB, alpha=0.72, edgecolor="white")
    median = float(np.median(lead_s))
    mean = float(np.mean(lead_s))
    ax.axvline(median, color="black", ls="--", lw=1, label=f"median = {median:.1f} s")
    ax.axvline(mean, color="black", ls=":", lw=1, label=f"mean   = {mean:.1f} s")
    ax.set_xlabel("lead-time before fault start [s]")
    ax.set_ylabel("true positives")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    ax.set_title(f"C. Lead-time distribution (TP = {len(lead_s)})",
                 fontsize=10.5, loc="left")

    fig.suptitle(
        "LMS Smart Monitor PoC — Random Forest baseline on synthetic mem / cpu faults  "
        "(10 rounds, ~0.5 Hz)",
        fontsize=12, y=1.04, x=0.04, ha="left",
    )
    return fig


# ======================================================================
# Figure 2 — architecture
# ======================================================================


def figure_arch():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.axis("off")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)

    def box(x, y, w, h, label, color="#f6f6f6", ec="#444"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.18",
                facecolor=color, edgecolor=ec, lw=1.0,
            )
        )
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9.5)

    def arrow(x1, y1, x2, y2, **kw):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                color=kw.pop("color", "#444"), lw=kw.pop("lw", 1.0), **kw,
            )
        )

    # Boxes
    box(0.3, 4.0, 2.7, 1.2, "Moodle 5 + MariaDB + Redis\n(Docker Compose)", "#e8f4ff")
    box(0.3, 1.8, 2.7, 1.2, "Locust\n~50 anon users", "#e8f4ff")
    box(3.6, 4.0, 2.5, 1.2, "Seeded faults\nmem / cpu", "#fff0e0")
    box(3.6, 1.8, 2.5, 1.2, "docker stats\n@ 0.5 Hz", "#e8f4ff")
    box(6.7, 4.0, 2.7, 1.2, "Sliding-window labeller\n(60-tick window / 60-tick horizon)", "#f0f0f0")
    box(6.7, 1.8, 2.7, 1.2, "RF predictor\n5-fold CV", "#f0f0f0")
    box(10.0, 2.9, 3.7, 1.5, "MAPE-K agent\nMonitor → Analyze → Plan → Execute", "#ffe8e8")

    # Arrows (forward path)
    arrow(3.0, 4.6, 3.6, 4.6)
    arrow(3.0, 2.4, 3.6, 2.4)
    arrow(6.1, 2.4, 6.7, 2.4)
    arrow(6.1, 4.6, 6.7, 4.6)
    arrow(9.4, 2.4, 11.85, 3.1, connectionstyle="arc3,rad=0.18")
    arrow(9.4, 4.6, 11.85, 4.3, connectionstyle="arc3,rad=-0.18")

    # Feedback edge (self-healing)
    arrow(10.0, 3.0, 1.6, 4.0,
          connectionstyle="arc3,rad=0.30", color="#cc4444", lw=1.1)
    ax.text(6.8, 0.55, "self-healing feedback → corrective action on the affected container",
            ha="center", color="#cc4444", fontsize=9.5)

    ax.set_title("LMS Smart Monitor PoC — experimental harness",
                 fontsize=12, loc="left", x=0.02)
    return fig


# ======================================================================
# Figure 3 — MAPE-K timeline (optional)
# ======================================================================


def figure_mape_k():
    log_path = ROOT / "results" / "mape_k.jsonl"
    if not log_path.exists():
        return None
    lines = [l for l in log_path.read_text().splitlines() if l.strip()]
    if not lines:
        return None
    df = pd.DataFrame([json.loads(l) for l in lines])
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values("ts").reset_index(drop=True)
    t_rel = (df["ts"] - df["ts"].iloc[0]).dt.total_seconds()
    probs = df.get("prob")

    fig, ax = plt.subplots(figsize=(11, 3.6))
    if probs is not None and probs.notna().any():
        ax.plot(t_rel, probs.fillna(np.nan).values, color=C_PROB, lw=1.3,
                label="predicted fault probability")
    ax.axhline(0.65, color=C_PROB, ls="--", lw=0.8, alpha=0.7,
               label="action threshold (0.65)")
    actions = df[df["action"].notna()] if "action" in df.columns else pd.DataFrame()
    if len(actions):
        for _, r in actions.iterrows():
            ax.axvline((r["ts"] - df["ts"].iloc[0]).total_seconds(),
                       color="black", ls=":", alpha=0.9)
        ax.text(0.02, 0.93, f"[HEAL] actions fired: {len(actions)}",
                transform=ax.transAxes, fontsize=10)
    else:
        ax.text(0.02, 0.92,
                "Agent ran on healthy traffic — no healing action triggered.\n"
                "See README → `make demo` for a fault-while-agent recording.",
                transform=ax.transAxes, fontsize=9, color="#555")

    ax.set_xlabel("time since agent start [s]")
    ax.set_ylabel("fault probability")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.set_title("MAPE-K agent — runtime trace", fontsize=12, loc="left")
    return fig


# ======================================================================
# Main
# ======================================================================


def main() -> None:
    print("[fig] inferring sample cadence ...")
    sec_per_tick = infer_seconds_per_tick()
    print(f"[fig] seconds_per_tick = {sec_per_tick:.2f}  (≈ {1/sec_per_tick:.2f} Hz)")

    print("[fig] rebuilding round-indexed windows ...")
    data = load_full()
    print(f"[fig] windows={len(data['y'])}  pos_rate={data['y'].mean():.3f}  "
          f"rounds={len(np.unique(data['rid']))}")

    print("[fig] computing 5-fold OOF probabilities ...")
    prob_oof = oof_probabilities(data["Xf"], data["y"])

    print("[fig] rendering main figure ...")
    fig = figure_main(data, prob_oof, sec_per_tick)
    fig.savefig(OUT / "poc_results.png")
    fig.savefig(OUT / "poc_results.pdf")
    plt.close(fig)
    print(f"  → {OUT / 'poc_results.png'}")
    print(f"  → {OUT / 'poc_results.pdf'}")

    print("[fig] rendering architecture diagram ...")
    fig = figure_arch()
    fig.savefig(OUT / "architecture.png")
    plt.close(fig)
    print(f"  → {OUT / 'architecture.png'}")

    print("[fig] rendering MAPE-K timeline ...")
    fig = figure_mape_k()
    if fig is None:
        print("  (no agent log; skipped)")
    else:
        fig.savefig(OUT / "mape_k_timeline.png")
        plt.close(fig)
        print(f"  → {OUT / 'mape_k_timeline.png'}")

    print("\n[fig] done.")


if __name__ == "__main__":
    main()
