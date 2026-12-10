PY ?= python3
export PYTHONPATH := src

.PHONY: setup data data-feedback process test-pipeline clean-processed

setup:
	$(PY) -m pip install -r requirements.txt

# Download core DishBrain files from OSF (~540 MB) into data/raw.
data:
	$(PY) -m dishbench.download

# Optional feedback-condition files (~660 MB more).
data-feedback:
	$(PY) -m dishbench.download --feedback

# Build data/processed from data/raw (~1-2 min).
process:
	$(PY) -m dishbench.process

# Fast check: 5 sessions per condition.
test-pipeline:
	$(PY) -m dishbench.process --limit 5

clean-processed:
	rm -rf data/processed/*

# Phase 3 analysis (after make process). Silicon simulation takes ~8 minutes.
.PHONY: analysis
analysis:
	$(PY) -m dishbench.activity
	$(PY) -m dishbench.fig_activity
	$(PY) -m dishbench.information
	$(PY) -m dishbench.fig_information
	$(PY) -m dishbench.learning
	$(PY) -m dishbench.fig_learning
	$(PY) -m dishbench.silicon
	$(PY) -m dishbench.energy
	$(PY) -m dishbench.fig_silicon
