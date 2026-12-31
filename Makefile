PYTHON ?= python3
RUFF ?= ruff
MYPY ?= mypy
PYTEST ?= pytest

.PHONY: help lint format typecheck test check clean build

help:
	@echo "Available targets:"
	@echo "  lint       Run ruff linter checks"
	@echo "  format     Format source code with ruff"
	@echo "  typecheck  Run mypy strict type checks"
	@echo "  test       Execute pytest suite"
	@echo "  check      Run lint, typecheck, and test"
	@echo "  build      Build wheel and sdist artifacts"
	@echo "  clean      Remove build and cache directories"

lint:
	$(RUFF) check src tests

format:
	$(RUFF) format src tests
	$(RUFF) check --fix src tests

typecheck:
	$(MYPY) src

test:
	$(PYTEST)

check: lint typecheck test

build:
	$(PYTHON) -m build

clean:
	rm -rf build dist src/*.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
