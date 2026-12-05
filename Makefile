PYTHON ?= python
IMAGE ?= yubi-bond-engine:latest

.PHONY: run test bench api docker-build docker-run

run:
	PYTHONPATH=src $(PYTHON) -m pytest
	PYTHONPATH=src $(PYTHON) -m yubi_bond_engine.cli --portfolio data/sample_portfolio.json --batch-size 5000

test:
	PYTHONPATH=src $(PYTHON) -m pytest

bench:
	PYTHONPATH=src $(PYTHON) -m yubi_bond_engine.cli --portfolio data/sample_portfolio.json --batch-size 10000

api:
	PYTHONPATH=src $(PYTHON) -m uvicorn yubi_bond_engine.api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t $(IMAGE) .

docker-run: docker-build
	docker run --rm $(IMAGE)
