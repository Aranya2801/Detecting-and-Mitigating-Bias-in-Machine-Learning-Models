PY ?= python

.PHONY: test audit benchmark tradeoff synthetic all clean

test:
	$(PY) -m pytest -q

audit:
	$(PY) -m biasaudit audit --dataset compas --attribute race --out results/audit_compas_race.md
	$(PY) -m biasaudit audit --dataset compas --attribute sex --out results/audit_compas_sex.md

benchmark:
	$(PY) experiments/benchmark.py --dataset compas --seeds 10
	$(PY) experiments/summarize.py --dataset compas

tradeoff:
	$(PY) experiments/tradeoff.py --dataset compas --attribute race --seeds 5

synthetic:
	$(PY) experiments/synthetic_study.py --seeds 5

all: test audit benchmark tradeoff synthetic

clean:
	rm -rf .pytest_cache **/__pycache__
