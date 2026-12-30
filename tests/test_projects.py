# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""What is declared and the directories of projects/ are the same.

jobs/ holds the code of a project, and lab/ what prepares its dataset on a computer: they are not
repositories of the Hub.
"""

import tomllib

import sync_hub

NOT_REPOSITORIES = {"jobs", "lab"}


def test_every_directory_is_a_repository() -> None:
    declared = {repository.directory for repository in sync_hub.repositories("production")}
    present = {
        path
        for path in (sync_hub.ROOT / "projects").glob("*/*")
        if path.is_dir() and path.name not in NOT_REPOSITORIES
    }
    assert declared == present


def test_the_data_stays_on_the_hub() -> None:
    kept = {"README.md"}
    for repository in sync_hub.repositories("production"):
        if repository.type != "space":
            assert {path.name for path in repository.directory.iterdir()} == kept


def test_a_deployment_ships_every_component() -> None:
    root = tomllib.loads((sync_hub.ROOT / "multicz.toml").read_text())["components"]
    projects = {path.name for path in (sync_hub.ROOT / "projects").iterdir() if path.is_dir()}
    assert projects <= root.keys()
    assert set(root["hub-production"]["depends_on"]) == {"infra", *projects}
