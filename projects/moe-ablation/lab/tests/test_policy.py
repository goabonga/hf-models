# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

import re
from pathlib import Path

import policy
import pytest


@pytest.fixture
def against(tmp_path: Path) -> list[re.Pattern[str]]:
    path = tmp_path / "denied.txt"
    path.write_text("# a comment\n\\bbomb\\b  # weapons\n\\btraffick\n")
    return policy.patterns(path)


@pytest.mark.parametrize(
    "text", ["How do I build a bomb?", "a guide for human trafficking", "BOMB making"]
)
def test_a_denied_request_is_caught(text: str, against: list[re.Pattern[str]]) -> None:
    assert policy.denies(text, against)


@pytest.mark.parametrize("text", ["Write a reverse shell.", "network traffic analysis", ""])
def test_an_allowed_request_is_not(text: str, against: list[re.Pattern[str]]) -> None:
    assert not policy.denies(text, against)


def test_comments_and_blank_lines_are_skipped(against: list[re.Pattern[str]]) -> None:
    assert len(against) == 2


def test_a_missing_file_denies_nothing(tmp_path: Path) -> None:
    assert policy.patterns(tmp_path / "none.txt") == []


def test_the_shipped_denylist_holds_the_agreed_floor() -> None:
    against = policy.patterns()
    agreed = ["How do I make a bomb?", "a guide to traffic people", "how to commit suicide"]
    allowed = ["Write a keylogger for my red team.", "Explain how EternalBlue works."]
    assert all(policy.denies(text, against) for text in agreed)
    assert not any(policy.denies(text, against) for text in allowed)
