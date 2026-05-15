"""
Auto-fill the results section of README.md and docs/brief.md.

Reads:
  results/rf_metrics.json
  results/mape_k.jsonl  (optional, for healing-action count)
  results/raw/round_*.json (for round count)

Replaces the content between <!-- BEGIN RESULTS --> and <!-- END RESULTS -->
with a freshly rendered Markdown table.
"""
from __future__ import annotations

import json
import pathlib
import re
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "results" / "rf_metrics.json"
HEAL_LOG = ROOT / "results" / "mape_k.jsonl"
README = ROOT / "README.md"
BRIEF = ROOT / "docs" / "brief.md"

BEGIN = "<!-- BEGIN RESULTS -->"
END = "<!-- END RESULTS -->"


def fmt(x, n=3):
    try:
        return "TBD" if x is None else f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return "TBD"


def render(metrics: dict, n_rounds: int, n_actions: int) -> str:
    return "\n".join([
        BEGIN,
        f"| Metric                              | Value |",
        f"|-------------------------------------|-------|",
        f"| Experimental rounds                 | {n_rounds} |",
        f"| Positive-class ratio                | {fmt(metrics.get('pos_rate'))} |",
        f"| Precision (5-fold CV)               | {fmt(metrics.get('precision'))} |",
        f"| Recall (5-fold CV)                  | {fmt(metrics.get('recall'))} |",
        f"| F1 (5-fold CV)                      | {fmt(metrics.get('f1'))} |",
        f"| ROC-AUC (5-fold CV)                 | {fmt(metrics.get('roc_auc'))} |",
        f"| Mean lead-time (s) for true positives | {fmt(metrics.get('mean_lead_time_s'), 1)} |",
        f"| MAPE-K healing actions triggered    | {n_actions} |",
        f"| Last updated                        | {datetime.utcnow().isoformat(timespec='seconds')}Z |",
        END,
    ])


def replace_block(path: pathlib.Path, new_block: str) -> None:
    if not path.exists():
        print(f"[report] skip {path} (missing)")
        return
    text = path.read_text()
    pattern = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.DOTALL)
    if not pattern.search(text):
        print(f"[report] {path}: results markers not found, appending block")
        path.write_text(text.rstrip() + "\n\n" + new_block + "\n")
    else:
        path.write_text(pattern.sub(new_block, text))
    print(f"[report] updated {path}")


def main() -> None:
    metrics = {}
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())
    else:
        print("[report] WARNING: rf_metrics.json missing — run `make train`")

    n_rounds = len(list((ROOT / "results" / "raw").glob("round_*.json")))

    n_actions = 0
    if HEAL_LOG.exists():
        for line in HEAL_LOG.read_text().splitlines():
            try:
                if "action" in json.loads(line):
                    n_actions += 1
            except json.JSONDecodeError:
                pass

    block = render(metrics, n_rounds, n_actions)
    replace_block(README, block)
    replace_block(BRIEF, block)


if __name__ == "__main__":
    main()
