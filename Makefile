SHELL := /bin/bash
VENV  := .venv
PY    := $(VENV)/bin/python
PIP   := $(VENV)/bin/pip

.PHONY: help setup up down wait load round experiment train report demo clean

help:
	@echo "Targets:"
	@echo "  setup       Create venv and install Python deps"
	@echo "  up          Bring up Moodle + DB + Redis + cAdvisor + Prometheus"
	@echo "  wait        Block until Moodle returns HTTP 200"
	@echo "  down        Stop and remove the stack (keeps volumes)"
	@echo "  load        Run a 5-minute baseline load against Moodle"
	@echo "  round F=mem Run one experimental round (5 min healthy / 2 min fault / 2 min cooldown)"
	@echo "  experiment  Run the full 10-round protocol (~90 min)"
	@echo "  train       Build dataset + train Random Forest predictor"
	@echo "  report      Auto-fill the results table in README.md and docs/brief.md"
	@echo "  demo        Print the 3-terminal demo recipe for screen recording"
	@echo "  clean       Remove results/ and the venv"

setup:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

up:
	docker compose -f infra/docker-compose.yml -p lms up -d

down:
	docker compose -f infra/docker-compose.yml -p lms down

wait:
	bash scripts/wait_moodle.sh

load:
	$(VENV)/bin/locust -f load/locustfile.py --headless -u 50 -r 5 -t 5m \
		--csv=results/raw/load_$$(date +%Y%m%d_%H%M%S) \
		--host=http://localhost:8080

round:
	F=$${F:-mem} bash scripts/run_round.sh

experiment:
	bash scripts/run_experiment.sh

train:
	$(PY) dataset/build.py
	$(PY) model/train_rf.py

report:
	$(PY) scripts/eval_report.py

demo:
	@echo ""
	@echo "  Open three terminals and run, in order:"
	@echo "    T1)  make load           # generates baseline traffic"
	@echo "    T2)  $(PY) agent/mape_k.py   # MAPE-K self-healing agent"
	@echo "    T3)  $(PY) chaos/faults.py mem --duration 120   # after ~60 s"
	@echo ""
	@echo "  Record T2 + Grafana / cAdvisor (http://localhost:8081) side-by-side."
	@echo ""

clean:
	rm -rf $(VENV) results/raw/* results/dataset.npz results/rf.joblib results/mape_k.jsonl
