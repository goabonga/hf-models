# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

.PHONY: help install format lint typecheck test shellcheck workflows

help: ## Show the targets
	@awk -F ':.*## ' '/^[a-z-]+:.*## / {printf "  make %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Install the tools
	uv sync

format: ## Format the Python files
	uv run ruff format

lint: ## Check the Python files
	uv run ruff format --check
	uv run ruff check

typecheck: ## Check the types
	uv run mypy

test: ## Run the tests
	uv run pytest

shellcheck: ## Check the shell scripts
	shellcheck $$(git ls-files '*.sh')

workflows: ## Check the workflows
	uv run actionlint
	uv run zizmor --no-progress --offline .github
