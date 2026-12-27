# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

from pathlib import Path
from unittest.mock import create_autospec

import pytest
import sync_hub
from huggingface_hub import HfApi

CONFIG = """
hub:
  namespace: someone
  repositories:
    project/model: {type: model, name: a-model}
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    config = tmp_path / "infra" / "configs" / "test" / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(CONFIG)
    directory = tmp_path / "projects" / "project" / "model"
    directory.mkdir(parents=True)
    (directory / "README.md").write_text("card")
    return tmp_path


def test_reads_the_repositories_of_the_environment(root: Path) -> None:
    directory = root / "projects" / "project" / "model"
    expected = sync_hub.Repository(directory, "someone/a-model", "model")
    assert sync_hub.repositories("test", root) == [expected]


def test_refuses_a_directory_without_card(root: Path) -> None:
    (root / "projects" / "project" / "model" / "README.md").unlink()
    with pytest.raises(SystemExit, match="nothing is synchronized"):
        sync_hub.repositories("test", root)


def test_sends_the_files_and_deletes_nothing(root: Path) -> None:
    api = create_autospec(HfApi, instance=True)
    [repository] = sync_hub.repositories("test", root)
    sync_hub.sync(api, repository, "message")
    api.upload_folder.assert_called_once_with(
        repo_id="someone/a-model",
        repo_type="model",
        folder_path=repository.directory,
        commit_message="message",
    )
