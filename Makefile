SHELL := /usr/bin/env bash

PY ?= python3
VENV ?= .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.DEFAULT_GOAL := help

.PHONY: help setup test lint generate distill eval-baseline eval-teacher clean

help:
	@printf '%s\n' \
		'o11y-alert-tuner' \
		'' \
		'  make setup         Create .venv and install runtime + dev dependencies' \
		'  make test          Run the pytest suite' \
		'  make lint          Run ruff (installed by make setup)' \
		'  make generate      Generate data/train_inputs.jsonl and data/eval_inputs.jsonl' \
		'  make distill       Distill verified teacher labels from DeepSeek' \
		'  make eval-baseline Evaluate the base model via local Ollama' \
		'  make eval-teacher  Evaluate the DeepSeek teacher on the eval set' \
		'  make clean         Remove caches (safe: does not touch data/ or models)' \
		'' \
		'Training runs manually; see README.md.'

$(PYTHON):
	@$(PY) -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' \
		|| { echo 'error: Python 3.11+ is required'; exit 1; }
	$(PY) -m venv $(VENV)
	$(PIP) install --upgrade pip

setup: $(PYTHON)
	$(PIP) install -e ".[dev]"
	@printf '%s\n' '' 'Ready. Next: make test && make generate'

test: $(PYTHON)
	$(PYTHON) -m pytest

lint: $(PYTHON)
	$(PYTHON) -m ruff check .

generate: $(PYTHON)
	$(PYTHON) scripts/generate_inputs.py --train-count 1000 --eval-count 100

distill: $(PYTHON)
	@test -n "$$DEEPSEEK_API_KEY" || { echo 'error: DEEPSEEK_API_KEY is not set'; exit 1; }
	$(PYTHON) scripts/distill.py

eval-baseline: $(PYTHON)
	$(PYTHON) eval/run_eval.py \
		--base-url $${OLLAMA_BASE_URL:-http://localhost:11434/v1} \
		--model $${OLLAMA_MODEL:-qwen3:4b-instruct-2507-q4_K_M} \
		--results-name $${BASELINE_RESULTS_NAME:-baseline-qwen3.5-4b}

eval-teacher: $(PYTHON)
	@test -n "$$DEEPSEEK_API_KEY" || { echo 'error: DEEPSEEK_API_KEY is not set'; exit 1; }
	$(PYTHON) eval/run_eval.py \
		--base-url $${DEEPSEEK_BASE_URL:-https://api.deepseek.com} \
		--model $${DEEPSEEK_MODEL:-deepseek-flash} \
		--results-name $${TEACHER_RESULTS_NAME:-deepseek-flash-teacher}

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
