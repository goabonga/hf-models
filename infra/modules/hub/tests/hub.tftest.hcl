# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

# Offline tests: the provider is mocked, no token is needed.

mock_provider "huggingface" {}

variables {
  namespace = "someone"
  repositories = {
    "project/model"   = { type = "model", name = "project" }
    "project/dataset" = { type = "dataset", name = "project", private = true }
    "project/space"   = { type = "space", name = "project", sdk = "gradio" }
  }
}

run "declares_each_repository" {
  command = plan

  assert {
    condition     = length(huggingface_repo.this) == 3
    error_message = "each entry must be a repository"
  }

  assert {
    condition     = alltrue([for r in huggingface_repo.this : r.namespace == "someone"])
    error_message = "the repositories must be in the namespace"
  }
}

run "is_public_unless_asked" {
  command = plan

  assert {
    condition     = !huggingface_repo.this["project/model"].private && huggingface_repo.this["project/dataset"].private
    error_message = "a repository is only private when its entry says so"
  }
}

run "refuses_an_unknown_type" {
  command = plan
  variables {
    repositories = { "project/bucket" = { type = "bucket", name = "project" } }
  }
  expect_failures = [var.repositories]
}

run "refuses_a_space_without_sdk" {
  command = plan
  variables {
    repositories = { "project/space" = { type = "space", name = "project" } }
  }
  expect_failures = [var.repositories]
}

run "refuses_a_repository_declared_twice" {
  command = plan
  variables {
    repositories = {
      "one/model" = { type = "model", name = "project" }
      "two/model" = { type = "model", name = "project" }
    }
  }
  expect_failures = [var.repositories]
}
