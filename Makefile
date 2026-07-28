.PHONY: install download features train replay test lint run

install:
	python -m pip install -e ".[dev]"

download:
	dispatchflow-download

features:
	dispatchflow-features

train:
	dispatchflow-train

replay:
	dispatchflow-replay

test:
	pytest

lint:
	ruff check .
	ruff format --check .

run:
	uvicorn dispatchflow.api:app --reload
