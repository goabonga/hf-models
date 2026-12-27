#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Sends the files of projects/ to the repositories of the Hub.

They are listed in infra/configs/<env>/config.yaml. Only what changed is sent. Nothing is deleted:
the models and the datasets are only on the Hub, where the jobs of the projects put them.

Needs HF_TOKEN, a token that may write to the repositories, which must exist.
"""

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Repository:
    directory: Path
    id: str
    type: str


def repositories(environment: str, root: Path = ROOT) -> list[Repository]:
    """The repositories of an environment, whose directories must exist"""
    path = root / "infra" / "configs" / environment / "config.yaml"
    hub = yaml.safe_load(path.read_text())["hub"]
    found = [
        Repository(root / "projects" / key, f"{hub['namespace']}/{entry['name']}", entry["type"])
        for key, entry in hub["repositories"].items()
    ]
    for repository in found:
        if not (repository.directory / "README.md").is_file():
            raise SystemExit(f"{repository.directory} has no README.md: nothing is synchronized")
    return found


def sync(api: HfApi, repository: Repository, message: str) -> None:
    api.upload_folder(
        repo_id=repository.id,
        repo_type=repository.type,
        folder_path=repository.directory,
        commit_message=message,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("environment", help="a directory of infra/configs/")
    parser.add_argument("--dry-run", action="store_true", help="only list the repositories")
    args = parser.parse_args()

    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True)
    api = HfApi()
    for repository in repositories(args.environment):
        source = repository.directory.relative_to(ROOT)
        print(f"{source} -> {repository.type} {repository.id}", flush=True)
        if not args.dry_run:
            sync(api, repository, f"Sync with {source} at {commit.strip()}")


if __name__ == "__main__":
    main()
