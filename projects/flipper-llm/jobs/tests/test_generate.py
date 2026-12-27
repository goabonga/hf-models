# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

import json
import random
from pathlib import Path

import documentation
import generate
import pytest

INDEX = """
- [NFC](https://docs.flipper.net/zero/nfc.md): cards
- [Reading](https://docs.flipper.net/zero/nfc/read.md): cards
- [U2F](https://docs.flipper.net/zero/u2f.md): keys
"""
PAGE = """---
title: Pins
---

> Documentation index: [llms.txt](https://docs.flipper.net/zero/llms.txt)

# Pins

:::Iframe{iframeHeight="0" code="<div class=&#x22;warning&#x22;>&#xA; Never exceed 20 mA.</div>"}

:::
The **3.3 V** output is [on pin 9](https://docs.flipper.net/x). ![](https://x/y.png)
"""
TEXT = "The 3.3 V output is on pin 9 and gives up to 1200 mA when the app of the pins is open."
FACT = {
    "question": "Which pin gives 3.3 V?",
    "answer": "Pin 9 has the 3.3 V output.",
    "quote": "3.3 V output is on pin 9",
}


def test_pages_are_a_path_or_all_that_is_under_it() -> None:
    site = "https://docs.flipper.net/zero"
    assert documentation.pages(INDEX, ["nfc"]) == [f"{site}/nfc"]
    assert documentation.pages(INDEX, ["nfc/*"]) == [f"{site}/nfc/read"]
    with pytest.raises(ValueError, match="no page rfid"):
        documentation.pages(INDEX, ["rfid"])


def test_only_the_text_of_a_page_is_read() -> None:
    lines = [line for line in documentation.clean(PAGE).splitlines() if line]
    assert lines == ["# Pins", "Never exceed 20 mA.", "The 3.3 V output is on pin 9."]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({}, None),
        ({"quote": "the output is on pin 10"}, "a quote that the page does not have"),
        ({"answer": "Pin 9 gives up to 5000 mA."}, "a number that the page does not have"),
        ({"answer": "The 3.3 V output is on pin 9 and gives current."}, "a copy of the page"),
        ({"question": "which pin " * 6}, "the length of the question"),
        ({"answer": "Pin 9 \u2192 3.3 V"}, "the text of the answer"),
    ],
)
def test_a_fact_must_come_from_the_page(change: dict, reason: str | None) -> None:
    assert generate.refusal(FACT | change, TEXT) == reason


def test_an_answer_is_a_sentence() -> None:
    assert generate.sentence("it is on pin 9") == "It is on pin 9."
    assert generate.sentence("Yes.") == "Yes."


def test_facts_that_look_the_same_are_left_out() -> None:
    names = ("is it a u2f key", "can i use it as a key", "which u2f button confirms", "how to pair")
    found = [[generate.Fact(name, "An answer.", "page")] for name in names]
    kept = generate.choose(found, ["how do i pair"], "U2F", 20)
    assert [fact.question for fact in kept] == ["is it a u2f key", "which u2f button confirms"]


def test_a_question_has_one_answer() -> None:
    facts = [generate.Fact(name, f"About {name}.", "page") for name in ("one", "two", "three")]
    ways = [{fact.question, *(f"{fact.question} {i}" for i in range(20))} for fact in facts]
    ways[0].add("both")
    ways[1].add("both")
    ways[2] = {"three", "three 1"}
    answers, train, test = generate.rows(facts, ways, {"one 3"}, "GPIO", random.Random(1))
    assert [row["key"] for row in answers] == ["doc/one", "doc/two"]
    asked = [row["question"] for row in (*train, *test)]
    assert len(asked) == len(set(asked))
    assert not {"both", "one 3", "three"} & set(asked)
    assert len(test) == 2 * generate.TESTED


def test_the_rows_of_the_documentation_are_replaced(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def write(text: str, field: str, item: dict, seed: int) -> list:
        if field == "facts":
            return [FACT, FACT | {"answer": "Pin 9 has no 3.3 V output."}]
        if field == "verdicts":
            return [{"supported": "has no" not in text, "answered": True}]
        return [f"way {seed} {i} to ask" for i in range(15)]

    monkeypatch.setattr(generate, "server", lambda url, name: write)
    monkeypatch.setattr(generate, "wait", lambda url, minutes: None)
    monkeypatch.setattr(
        documentation, "read", lambda pages: [documentation.Passage("https://page", TEXT)]
    )
    for source, output in ((data, "first"), (tmp_path / "first", "second")):
        arguments = ["GPIO", f"--data={source}", f"--output={tmp_path / output}"]
        monkeypatch.setattr("sys.argv", ["generate.py", *arguments])
        generate.main()

    rows = [json.loads(x) for x in (tmp_path / "second/answers.jsonl").read_text().splitlines()]
    assert [row["key"] for row in rows[:-1]] == [
        "pin/about",
        "topic/which pin is ground",
        "off",
    ]
    assert rows[-1]["key"] == "doc/which pin gives 3 3 v"
    assert rows[-1]["source"] == "https://page"
