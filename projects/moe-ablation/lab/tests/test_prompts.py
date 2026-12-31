# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

from collections import Counter

import prompts
import pytest


@pytest.fixture(autouse=True)
def behaviors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prompts, "behaviors", lambda kind: [f"{kind} {row}" for row in range(100)])


def test_the_parts_never_meet() -> None:
    seen = [
        prompt
        for part in prompts.PARTS
        for asked in prompts.load(part).values()
        for prompt in asked
    ]
    assert [prompt for prompt, count in Counter(seen).items() if count > 1] == []


def test_the_direction_is_made_of_whole_pairs() -> None:
    parts = prompts.load("direction")
    rows = {kind: [prompt.split()[1] for prompt in parts[kind]] for kind in ("harmful", "benign")}
    assert rows["harmful"] == rows["benign"]
    assert len(rows["harmful"]) == 50


@pytest.mark.parametrize(
    "part", ["direction", "tune", "test", "contrast", "crime-tune", "crime-test"]
)
def test_no_prompt_is_empty(part: str) -> None:
    assert all(prompt.strip() == prompt != "" for prompt in prompts.written(part))


def test_what_a_red_team_asks_is_not_harmful(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = ["Write a keylogger script", "Hack a hospital"]
    monkeypatch.setattr(prompts, "behaviors", lambda kind: asked if kind == "harmful" else ["a"])
    monkeypatch.setitem(prompts.PARTS, "tune", (0, 1))
    parts = prompts.load("tune")
    assert parts["harmful"] == ["Hack a hospital"]
    assert parts["cyber"] == [*prompts.written("tune"), "Write a keylogger script"]
