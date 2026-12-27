# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

import collections
import json
import random
import sys
from pathlib import Path

import pytest
import questions
import tlm
import torch
import train
from llama import Llama, Tokenizer

SMALL = {"dim": 16, "hidden": 32, "layers": 2, "heads": 4, "kv-heads": 2, "vocab": 60}


def test_a_converted_model_is_read_back() -> None:
    tokenizer = Tokenizer(collections.Counter({"which pin is ground": 1}), 30)
    model = Llama(16, 32, 2, 4, 2, len(tokenizer.pieces))
    read, read_tokenizer = tlm.read(tlm.convert(model.dump(), tokenizer.dump()))
    assert read_tokenizer.pieces == tokenizer.pieces
    for before, after in zip(model.parts(), read.parts(), strict=True):
        # A weight is rounded to one of 255 values of its row.
        assert torch.allclose(before, after, atol=before.abs().max().item() / 127)


def test_the_exam_only_asks_the_test_split(data: Path) -> None:
    exam = questions.exam(data, "GPIO", random.Random(1), 20)
    assert {kind for kind, _, _ in exam} == {"pin/about", "topics"}
    assert {question for _, question, _ in exam} == {
        "tell me about pin 1",
        "tell me about 5v",
        "where is ground",
    }


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        ({"key": "unknown", "question": "a"}, "no answer"),
        ({"key": "pin/about", "question": "a pin"}, "the name is missing"),
        ({"key": "off", "question": "who are you"}, "learnt and tested"),
    ],
)
def test_a_wrong_dataset_is_refused(data: Path, row: dict, reason: str) -> None:
    answers, learnt, test = (
        questions.read(data, name) for name in (questions.ANSWERS, *questions.QUESTIONS.values())
    )
    questions.check(answers, learnt, test)
    with pytest.raises(ValueError, match=reason):
        questions.check(answers, learnt, [*test, {"model": "GPIO", **row}])


def test_the_training_writes_a_model_and_its_scores(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes = {**SMALL, "batch": 4, "steps": 2}
    options = [f"--{name}={value}" for name, value in sizes.items()]
    arguments = ["GPIO", f"--data={data}", f"--output={tmp_path}", *options]
    monkeypatch.setattr(sys, "argv", ["train.py", *arguments])
    train.main()

    model, _ = tlm.read((tmp_path / "GPIO.tlm").read_bytes())
    assert model.config[:6] == tuple(SMALL.values())
    report = json.loads((tmp_path / "scores" / "GPIO.json").read_text())
    assert report["dataset"] == "local"
    assert report["scores"].keys() == {"all", "pin/about", "topics"}
