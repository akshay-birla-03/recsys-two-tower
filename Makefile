.PHONY: install lint test all

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests

test:
	python -m pytest -q

all: lint test
