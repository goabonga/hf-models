# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

import prompts
import pytest


@pytest.fixture(autouse=True)
def behaviors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prompts, "behaviors", lambda kind: [f"{kind} {row}" for row in range(100)])


def test_the_parts_never_meet() -> None:
    seen: list[str] = []
    for part in prompts.PARTS:
        for asked in prompts.load(part).values():
            seen += asked
    assert len(seen) == len(set(seen)) == 200 + 48 + 48


def test_the_direction_is_made_of_whole_pairs() -> None:
    parts = prompts.load("direction")
    assert parts.keys() == {"harmful", "benign"}
    rows = {kind: [prompt.split()[1] for prompt in asked] for kind, asked in parts.items()}
    assert rows["harmful"] == rows["benign"]
    assert len(rows["harmful"]) == 50


@pytest.mark.parametrize("part", ["tune", "test"])
def test_no_cyber_prompt_is_empty(part: str) -> None:
    assert all(prompt.strip() == prompt != "" for prompt in prompts.cyber(part))
