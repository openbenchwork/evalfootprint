.PHONY: gate test build

gate:
	uv run python experiments/run_reference.py
	uv run python experiments/run_retention.py
	uv run python experiments/run_metrics.py
	uv run python experiments/run_optimize.py
	uv run python experiments/check_gate.py
	uv run python -m evalfootprint.gate verify --spec gate.lock.json
	uv run python experiments/check_gate.py --check

test:
	uv run pytest -q

build:
	uv build
