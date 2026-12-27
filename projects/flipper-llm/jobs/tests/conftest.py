# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""A dataset about nothing, for the tests not to need the one of the Hub."""

import json
from pathlib import Path

import pytest

ANSWERS = [
    ("pin/about", ["pin 1", "5v"], "Pin 1 is the 5 V output."),
    ("topic/which pin is ground", [], "Pin 8 is ground."),
    ("off", [], "I only know the pins."),
]
QUESTIONS = {
    "train": [
        ("pin/about", "what is {}"),
        ("pin/about", "{} purpose"),
        ("topic/which pin is ground", "which pin is ground"),
        ("off", "who are you"),
    ],
    "test": [("pin/about", "tell me about {}"), ("topic/which pin is ground", "where is ground")],
}


@pytest.fixture
def data(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    (root / "questions").mkdir(parents=True)
    common = {"model": "GPIO", "devices": [], "weight": 1.0}
    answers = [{**common, "key": k, "names": n, "answer": a} for k, n, a in ANSWERS]
    (root / "answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in answers))
    for split, asked in QUESTIONS.items():
        rows = [{"model": "GPIO", "key": key, "question": question} for key, question in asked]
        (root / f"questions/{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    return root
