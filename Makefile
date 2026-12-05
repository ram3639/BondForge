PYTHON ?= python

.PHONY: install lint test bench api run docker-build docker-run

install:
	$(PYTHON) -m pip install --no-cache-dir -r requirements.txt

lint:
	$(PYTHON) -m ruff check src tests benchmarks

test:
	$(PYTHON) -m ruff check src tests benchmarks
	$(PYTHON) -m pytest

bench:
	PYTHONPATH=src $(PYTHON) benchmarks/bench_batch.py

api:
	PYTHONPATH=src $(PYTHON) -m uvicorn bond_engine.api:app --host 0.0.0.0 --port 8000

run:
	PYTHONPATH=src $(PYTHON) -m bond_engine.demo

docker-build:
	docker build -t bondforge:latest .

docker-run:
	docker run --rm bondforge:latest
