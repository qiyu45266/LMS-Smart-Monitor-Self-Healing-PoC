# LMS Smart Monitor + Self-Healing — PoC

A small two-week proof-of-concept that mirrors the experimental harness
pattern used by **USI STAR Lab** for failure prediction on Learning
Management Systems. Built as preparatory work for a Master's thesis
application under **Prof. Mauro Pezzè** (supervisor) and **Rahim Heydarov**
(co-supervisor).

The PoC is intentionally small in scope: its purpose is to demonstrate
that the candidate has internalised the full empirical loop
(testbed → workload → seeded faults → telemetry → labelling → DL
predictor → MAPE-K self-healing) on an open-source LMS (**Moodle**),
so that on day 1 of the thesis the focus can shift directly to
transferring and tuning STAR Lab's monitor onto **Alemira**.

---

## 1. Architecture

```
                   ┌──────────────────────────────────────────────┐
                   │            PoC Experimental Harness          │
                   └──────────────────────────────────────────────┘

   ┌──────────┐    ┌───────────┐    ┌──────────────┐    ┌──────────────┐
   │  Moodle  │◀──▶│  Locust   │    │  Seeded      │    │ docker stats │
   │  + DB +  │    │ (50 users)│    │  faults      │───▶│  @ 1 Hz      │
   │  Redis   │    │           │    │ (mem / cpu)  │    │ (Python)     │
   └──────────┘    └───────────┘    └──────────────┘    └──────┬───────┘
        ▲                                                      │
        │                                                      ▼
        │                                       ┌──────────────────────────┐
        │                                       │  dataset/build.py        │
        │                                       │  (60s window, 60s lead)  │
        │                                       └─────────────┬────────────┘
        │                                                     ▼
        │                                       ┌──────────────────────────┐
        │                                       │  Random Forest predictor │
        │                                       │  (P / R / F1 / lead-time)│
        │                                       └─────────────┬────────────┘
        │                                                     ▼
        │     ┌─────────────────────────────────────────────────────────┐
        └─────│  MAPE-K agent: Monitor → Analyze → Plan → Execute → K  │
              │  rule-based corrective actions on container layer       │
              └─────────────────────────────────────────────────────────┘
```

| Stage | Component | Tool |
|-------|-----------|------|
| Testbed | Moodle 5.0 + MariaDB 11 + Redis 8 (Bitnami legacy images) | Docker Compose |
| Workload | ~50 synthetic users (front page → search → login → theme assets) | Locust |
| Seeded faults | Memory pressure, CPU spike (extensible to disk I/O, DB latency) | Pure shell, no extra binaries |
| Telemetry | Container metrics @ 1 Hz via `docker stats` | Python (no cAdvisor/Prometheus deps) |
| Predictor | 60 s window, 60 s prediction horizon | scikit-learn RandomForest |
| Self-healing | MAPE-K loop with rule-based action plan | Python |

> **Telemetry note.** An earlier draft used cAdvisor + Prometheus, which
> is the right fit for STAR Lab's full harness. Under Colima on macOS,
> cAdvisor does not enrich metrics with docker labels (id-only output),
> so the PoC falls back to `docker stats`. The thesis-time harness
> should restore a proper telemetry stack matching STAR Lab's pipeline.

---

## 2. Quickstart

```bash
# 0. Prereqs: Docker Desktop / Colima, Python 3.10+, ~16 GB RAM free.
make setup        # install Python deps in a venv (one-off)
make up           # start Moodle + MariaDB + Redis (Bitnami legacy images)
make wait         # block until Moodle responds 200 (~30 s on Apple Silicon)

# 1. Run 10 experimental rounds (~90 min total)
make experiment   # alternating healthy / mem-fault / cpu-fault rounds

# 2. Build dataset + train baseline predictor
make train

# 3. End-to-end MAPE-K demo (record this with QuickTime / OBS)
make demo         # in three terminals: load, agent, fault injection

# 4. Auto-generate the results table for the email brief
make report

# 5. Teardown
make down
```

---

## 3. Results

> Populate the table below after running `make report` — it overwrites
> the placeholders automatically using `results/dataset.npz` and
> `results/rf.joblib`.

<!-- BEGIN RESULTS -->
| Metric                              | Value |
|-------------------------------------|-------|
| Experimental rounds                 | 10 |
| Positive-class ratio                | 0.633 |
| Precision (5-fold CV)               | 0.995 |
| Recall (5-fold CV)                  | 0.995 |
| F1 (5-fold CV)                      | 0.995 |
| ROC-AUC (5-fold CV)                 | 1.000 |
| Mean lead-time (s) for true positives | 14.7 |
| MAPE-K healing actions triggered    | 0 |
| Last updated                        | 2026-05-13T16:07:34Z |
<!-- END RESULTS -->

---

## 4. Mapping to the thesis proposal

| Proposal item | PoC analogue | Thesis-time replacement |
|---|---|---|
| Alemira testbed | Bitnami Moodle in Docker | SIT Alemira sandbox via existing collaboration |
| STAR Lab's smart monitor | scikit-learn RF on windowed features | STAR Lab's DL monitor (LSTM/TCN/Transformer) |
| Tuning for new platform | Feature scaling + threshold sweep (`model/train_rf.py`) | Domain adaptation, full retraining on Alemira metric streams |
| Self-healing extension | MAPE-K agent with 4-action rule table | Richer action catalog + learned policy / safety guards |
| Field data | Synthetic seeded-fault workload | Real Alemira field telemetry |

See `docs/thesis_mapping.md` for the full crosswalk.

---

## 5. Repository layout

```
op1/
├── infra/         Docker Compose stack (Moodle + DB + Redis + cAdvisor + Prom)
├── load/          Locust workload generator
├── chaos/         Fault injection scripts (mem, cpu)
├── collector/     1 Hz Prometheus scraper → Parquet
├── dataset/       Windowing + labelling pipeline
├── model/         RandomForest training + predictor wrapper
├── agent/         MAPE-K self-healing agent
├── scripts/       Round runner + experiment driver + report generator
├── docs/          Architecture, brief, thesis mapping
└── results/       (gitignored) Raw parquets, datasets, models, reports
```

---

## 6. Honest limitations

* Workload is anonymous and theme/cache-biased — real Alemira sessions
  (auth, quiz attempts, file uploads) will have a richer signature.
* Faults are synthetic resource saturations — they do not yet cover
  application-level bugs (race conditions, broken plugins).
* The predictor is a Random Forest baseline; STAR Lab's DL monitor is
  the real target. RF is used here only to keep the PoC executable
  end-to-end in 4–5 days.
* MAPE-K policy is rule-based, not learned. Safety guards (e.g. action
  rate-limits, blast-radius) are minimal.

These are exactly the dimensions the thesis would lift from PoC quality
to thesis quality.
