.PHONY: install lint format typecheck test test-unit test-integration ingest eval eval-compare up down logs clean

UV ?= uv
EXPERIMENT ?= hybrid_rerank

install:
	$(UV) sync

lint:
	$(UV) run ruff check src tests scripts
	$(UV) run ruff format --check src tests scripts

format:
	$(UV) run ruff format src tests scripts
	$(UV) run ruff check --fix src tests scripts

typecheck:
	$(UV) run mypy src

test:
	$(UV) run pytest -q

test-unit:
	$(UV) run pytest -q -m "not integration"

test-integration:
	$(UV) run pytest -q -m integration

ingest:
	$(UV) run python scripts/download_docs.py
	$(UV) run python scripts/ingest.py

eval:
	$(UV) run python scripts/run_eval.py --config configs/experiments/$(EXPERIMENT).yaml

eval-compare:
	$(UV) run python scripts/run_eval.py --compare

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
