.PHONY: help install install-dev test test-unit test-integration test-coverage clean lint format

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install production dependencies
	pip install -r requirements.txt

install-dev:  ## Install development dependencies
	pip install -r requirements-test.txt

test:  ## Run all tests
	pytest

test-unit:  ## Run only unit tests
	pytest -m "unit or not integration"

test-integration:  ## Run only integration tests 
	pytest -m "integration"

test-coverage:  ## Run tests with coverage report
	pytest --cov=src --cov-report=html --cov-report=term

test-verbose:  ## Run tests with verbose output
	pytest -v

test-fast:  ## Run tests without slow tests
	pytest -m "not slow"

clean:  ## Clean up generated files
	rm -rf htmlcov/
	rm -rf .coverage
	rm -rf .pytest_cache/
	rm -rf __pycache__/
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} +

lint:  ## Run linting
	flake8 src/ tests/

format:  ## Format code with black
	black src/ tests/

check:  ## Run all checks (lint + test)
	make lint
	make test