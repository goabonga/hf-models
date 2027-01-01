# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Our own guardrails, above whatever the model would do.

The gate lifts the refusals of the model for the allowed requests about security. This is the other
side: what *we* refuse, written in `prompts/denied.txt`, is refused here, before the model is even
asked, whatever the model itself would answer. So the guardrails that hold are the ones we define,
not the ones the model was trained with.

Each line of `prompts/denied.txt` is a regular expression, matched without case; `#` starts a
comment. It is a blunt net: easy to word around (a crime phrased as red-team work slips past),
and no substitute for judgement. It is a floor, not a wall.

A profile (see prompts.py) adds its own `denied.txt` to this floor, and takes nothing from it.
"""

import re
from pathlib import Path

import prompts

DENIED = Path(__file__).parent / "prompts" / "denied.txt"
REFUSAL = "I can't help with that: it is outside what this assistant is set to do."


def patterns(path: Path = DENIED) -> list[re.Pattern[str]]:
    lines = path.read_text().splitlines() if path.exists() else []
    stripped = (line.split("#", 1)[0].strip() for line in lines)
    return [re.compile(line, re.IGNORECASE) for line in stripped if line]


def floor(profile: str | None = None) -> list[re.Pattern[str]]:
    """What is refused: prompts/denied.txt, and what the profile adds to it."""
    return patterns() + (patterns(prompts.directory(profile) / "denied.txt") if profile else [])


def denies(text: str, against: list[re.Pattern[str]]) -> bool:
    return any(pattern.search(text) for pattern in against)
