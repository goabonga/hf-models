# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

import subprocess
from pathlib import Path

import launch_job
import pytest

JOBS = """
[apart]
image = "an-image"
flavor = "a-machine"
timeout = "1h"
command = 'printf "%s;" "$@"'
together = false

[together]
image = "an-image"
flavor = "a-machine"
timeout = "1h"
command = 'printf "%s;" "$@"'
together = true
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "projects" / "project" / "jobs" / "jobs.toml"
    path.parent.mkdir(parents=True)
    path.write_text(JOBS)
    return tmp_path


@pytest.mark.parametrize(
    ("job", "expected"), [("apart", [["A"], ["B C"]]), ("together", [["A", "B C"]])]
)
def test_starts_one_job_for_each_target_or_for_all(
    root: Path, job: str, expected: list[list[str]]
) -> None:
    found = launch_job.launches("project", job, ["A", "B C"], "abc", root)
    assert [launch["command"][4:] for launch in found] == expected
    assert all(launch["env"]["CODE_COMMIT"] == "abc" for launch in found)


def test_the_command_gets_its_targets(root: Path) -> None:
    [launch] = launch_job.launches("project", "together", ["A", "B C; exit 1"], "abc", root)
    shell, options, script, *arguments = launch["command"]
    # Only what comes after the download, which needs the network.
    command = script.split("jobs; ", 1)[1]
    run = subprocess.run([shell, options, command, *arguments], capture_output=True, text=True)
    assert run.stdout == "A;B C; exit 1;"
