# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

.PHONY: help fmt fmt-check validate test

help: ## Show the targets
	@awk -F ':.*## ' '/^[a-z-]+:.*## / {printf "  make -C infra %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

fmt: ## Format the files
	tofu fmt -recursive modules
	terragrunt hcl format

fmt-check: ## Check the format
	tofu fmt -check -recursive modules
	terragrunt hcl format --check

validate: ## Check the module, without a token
	tofu -chdir=modules/hub init -backend=false -input=false
	tofu -chdir=modules/hub validate

test: ## Test the module, without a token
	tofu -chdir=modules/hub init -backend=false -input=false
	tofu -chdir=modules/hub test
