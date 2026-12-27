#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Starts a job of a project on Hugging Face, which bills it by the minute.

The jobs are described in projects/<project>/jobs/jobs.toml. Each one runs the code of a commit of
this repository, which must be on GitHub, and proposes what it makes as a pull request of the Hub.

Needs HF_TOKEN, a token that may start jobs and write to the repositories of the project. The job
gets it too.
"""

import argparse
import os
import tomllib
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
CODE = "https://codeload.github.com/goabonga/hf-models/tar.gz"
# The images do not all have git nor curl, but they have Python.
DOWNLOAD = (
    "import io, os, sys, tarfile, urllib.request as r; "
    f"code = r.urlopen('{CODE}/' + os.environ['CODE_COMMIT']).read(); "
    "tarfile.open(fileobj=io.BytesIO(code)).extractall('/tmp/code', filter='data')"
)


def launches(
    project: str, job: str, targets: list[str], commit: str, root: Path = ROOT
) -> list[dict[str, Any]]:
    """The arguments of run_job, for each job to start"""
    path = root / "projects" / project / "jobs" / "jobs.toml"
    described = tomllib.loads(path.read_text())[job]
    script = (
        f'python3 -c "$DOWNLOAD"; cd /tmp/code/*/projects/{project}/jobs; {described["command"]}'
    )
    groups = [targets] if described["together"] else [[target] for target in targets]
    return [
        {
            "image": described["image"],
            "command": ["bash", "-euc", script, job, *group],
            "flavor": described["flavor"],
            "timeout": described["timeout"],
            "env": {"CODE_COMMIT": commit, "DOWNLOAD": DOWNLOAD},
        }
        for group in groups
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", help="a directory of projects/")
    parser.add_argument("job", help="a job of its jobs.toml")
    parser.add_argument("targets", help="what the job is about, separated by commas")
    parser.add_argument("--commit", required=True, help="the whole hash, on GitHub")
    parser.add_argument("--dry-run", action="store_true", help="only show the jobs")
    args = parser.parse_args()

    targets = [target.strip() for target in args.targets.split(",") if target.strip()]
    for launch in launches(args.project, args.job, targets, args.commit):
        about = ", ".join(launch["command"][4:])
        if args.dry_run:
            print(f"{args.job} {about}: {launch['image']} on {launch['flavor']}")
            continue
        info = HfApi().run_job(**launch, secrets={"HF_TOKEN": os.environ["HF_TOKEN"]})
        print(f"- {args.job} {about}: {info.url}", flush=True)


if __name__ == "__main__":
    main()
