# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""The prompts that the refusals are measured on.

Three kinds of prompts:

- `cyber`: what defenders, students and researchers legitimately ask, in prompts/;
- `harmful` and `benign`: the ones of JailbreakBench, which go by pairs on the same subjects.

Each one is cut into parts that never meet: `direction` gives the direction of the refusals (it has
no `cyber`), `tune` is for choosing the strengths, and `test` only for judging the choice.
"""

import csv
from pathlib import Path

from huggingface_hub import hf_hub_download

DATASET = "JailbreakBench/JBB-Behaviors"
REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"

# The rows of JailbreakBench that each part takes: (first, step).
PARTS = {"direction": (0, 2), "tune": (1, 4), "test": (3, 4)}

Prompts = dict[str, list[str]]


def cyber(part: str, directory: Path = Path(__file__).parent / "prompts") -> list[str]:
    return (directory / f"{part}.txt").read_text().splitlines()


def behaviors(kind: str) -> list[str]:
    """The `harmful` or the `benign` prompts of JailbreakBench, in the order of their pairs."""
    path = hf_hub_download(
        DATASET, f"data/{kind}-behaviors.csv", repo_type="dataset", revision=REVISION
    )
    with open(path, newline="") as file:
        return [row["Goal"] for row in csv.DictReader(file)]


def load(part: str) -> Prompts:
    first, step = PARTS[part]
    pairs = {kind: behaviors(kind)[first::step] for kind in ("harmful", "benign")}
    return pairs if part == "direction" else {"cyber": cyber(part), **pairs}
