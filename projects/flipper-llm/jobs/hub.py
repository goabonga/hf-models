# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""The dataset and the models, which are only on the Hub.

Nothing is written to their main branch: what a job makes is proposed as a pull request of the Hub.
"""

import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

REPOSITORY = "goabonga/flipper-llm"
CODE = "https://github.com/goabonga/hf-models"


def dataset(directory: Path | None, revision: str) -> tuple[Path, str]:
    """The files of the dataset and their commit, or the ones of a local directory"""
    if directory:
        return directory, "local"
    commit = HfApi().dataset_info(REPOSITORY, revision=revision).sha or revision
    root = snapshot_download(
        REPOSITORY, repo_type="dataset", revision=commit, allow_patterns="data/**"
    )
    return Path(root) / "data", commit


def models(directory: Path | None, revision: str = "main") -> Path:
    """The published .tlm files, or the ones of a local directory"""
    if directory:
        return directory
    return Path(snapshot_download(REPOSITORY, revision=revision, allow_patterns="*.tlm"))


def propose(repo_type: str, files: dict[str, bytes], title: str, description: str) -> str:
    """Opens a pull request with the files, and returns its address"""
    commit = os.environ.get("CODE_COMMIT")
    made = f"Made by [this code]({CODE}/tree/{commit})" if commit else "Made by hand"
    if job := os.environ.get("HF_JOB_ID"):
        made += f", in the job `{job}`"
    info = HfApi().create_commit(
        REPOSITORY,
        [CommitOperationAdd(path, content) for path, content in files.items()],
        commit_message=title,
        commit_description=f"{description}\n\n{made}.",
        repo_type=repo_type,
        create_pr=True,
    )
    return str(info.pr_url)
