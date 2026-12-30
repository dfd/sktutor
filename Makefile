.PHONY: clean clean-test clean-pyc clean-build lint typecheck test test-matrix \
	coverage docs build help
.DEFAULT_GOAL := help
define BROWSER_PYSCRIPT
import os, webbrowser, sys
from urllib.request import pathname2url

webbrowser.open("file://" + pathname2url(os.path.abspath(sys.argv[1])))
endef
export BROWSER_PYSCRIPT

define PRINT_HELP_PYSCRIPT
import re, sys

for line in sys.stdin:
	match = re.match(r'^([a-zA-Z_-]+):.*?## (.*)$$', line)
	if match:
		target, help = match.groups()
		print("%-20s %s" % (target, help))
endef
export PRINT_HELP_PYSCRIPT
# versions for each row are in scripts/test_env.sh
ROWS := oldest baseline py311 py39-newest py310-newest py312 py313 py314 newest
# number of rows to test at the same time
JOBS ?= 4
BROWSER := python3 -c "$$BROWSER_PYSCRIPT"

help:
	@python3 -c "$$PRINT_HELP_PYSCRIPT" < $(MAKEFILE_LIST)

clean: clean-build clean-pyc clean-test ## remove all build, test, coverage and Python artifacts

clean-build: ## remove build artifacts
	rm -fr build/
	rm -fr dist/
	rm -fr docs/_build/

clean-pyc: ## remove Python file artifacts
	find src tests docs -name '*.py[co]' -exec rm -f {} +
	find src tests docs -name '__pycache__' -exec rm -fr {} +

clean-test: ## remove test and coverage artifacts
	rm -fr .pytest_cache/
	rm -fr .ruff_cache/
	rm -f .coverage
	rm -fr htmlcov/

lint: ## check style with ruff
	uv run ruff check

typecheck: ## check types with ty
	uv run ty check

test: ## run tests quickly with the default Python
	uv run pytest

test-matrix: ## run tests on every supported set of versions
	$(MAKE) --keep-going --jobs=$(JOBS) --output-sync=target \
		$(addprefix test-row-,$(ROWS))

test-row-%: # run tests on one row, such as test-row-oldest
	scripts/test_env.sh $*

coverage: ## check code coverage quickly with the default Python
	uv run pytest --cov --cov-report=term --cov-report=html
	$(BROWSER) htmlcov/index.html

docs: ## generate Sphinx HTML documentation, including API docs
	uv run --group docs sphinx-build -b html docs docs/_build/html

build: ## build source and wheel packages
	rm -fr dist/
	uv build
	ls -l dist
