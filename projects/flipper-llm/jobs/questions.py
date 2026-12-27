# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Questions and answers to train and to test a model, from the files of the dataset."""

import json
import random
import re
from pathlib import Path
from typing import NamedTuple

ANSWERS = "answers.jsonl"
QUESTIONS = {"train": "questions/train.jsonl", "test": "questions/test.jsonl"}

SUFFIXES = ("",) * 12 + (" please", " on the flipper", " exactly", " thanks")
PREFIXES = ("", "", "", "", "please ", "hey ", "tell me ", "i want to know ", "so ")
# Said around the names
OWNERS = ("", "", "my ", "a ", "the ")


class Fact(NamedTuple):
    """An answer. Each name can be put in each of the questions"""

    key: str
    answer: str
    names: list
    questions: list
    weight: float
    # What can be said after the name: my came gate
    devices: tuple


def read(data: Path, name: str) -> list:
    return [json.loads(line) for line in (data / name).read_text().splitlines()]


def models(data: Path) -> list:
    """The names of the models, in the order of the files"""
    return list(dict.fromkeys(row["model"] for row in read(data, ANSWERS)))


def facts(data: Path, model: str, split: str = "train") -> list:
    """What a split asks to the model"""
    questions: dict = {}
    for row in read(data, QUESTIONS[split]):
        if row["model"] == model:
            questions.setdefault(row["key"], []).append(row["question"])
    return [
        Fact(
            row["key"],
            row["answer"],
            row["names"] or [""],
            questions[row["key"]],
            row["weight"],
            tuple(row["devices"]),
        )
        for row in read(data, ANSWERS)
        if row["model"] == model and row["key"] in questions
    ]


def check(answers: list, train: list, test: list) -> None:
    """Raises ValueError when the files do not agree with each other"""
    named = {(row["model"], row["key"]): bool(row["names"]) for row in answers}
    for row in (*train, *test):
        key = row["model"], row["key"]
        if key not in named:
            raise ValueError(f"no answer to {row}")
        if ("{}" in row["question"]) != named[key]:
            raise ValueError(f"the name is missing, or is not expected: {row}")
    asked = [{(r["model"], r["key"], r["question"]) for r in split} for split in (train, test)]
    if both := asked[0] & asked[1]:
        raise ValueError(f"learnt and tested: {both}")
    if unasked := named.keys() - {(model, key) for model, key, _ in asked[0]}:
        raise ValueError(f"never asked: {unasked}")


def exam(data: Path, model: str, rng: random.Random, count: int) -> list:
    """(kind, question, answer) of the test split, as many for each kind of question"""
    kinds: dict = {}
    for fact in facts(data, model, "test"):
        prefix = fact.key.split("/")[0]
        kind = {"topic": "topics", "doc": "documentation"}.get(prefix, fact.key)
        kinds.setdefault(kind, []).append(fact)
    out = []
    for kind, choices in kinds.items():
        for _ in range(count):
            fact = rng.choice(choices)
            question = rng.choice(fact.questions).format(rng.choice(fact.names))
            out.append((kind, question, fact.answer))
    return out


def misspell(rng: random.Random, text: str) -> str:
    """Make a typing mistake in a word, leaving the numbers alone"""
    places = [i for i in range(1, len(text) - 1) if text[i - 1 : i + 2].isalpha()]
    if not places:
        return text
    i = rng.choice(places)
    kind = rng.randrange(3)
    if kind == 0:
        return text[:i] + text[i + 1 :]
    if kind == 1:
        return text[:i] + text[i + 1] + text[i] + text[i + 2 :]
    return text[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + text[i + 1 :]


def dress(rng: random.Random, question: str, name: str, devices: tuple) -> str:
    """Name a thing like its owner: my came gate"""
    if not devices or rng.random() < 0.6:
        return name
    before, after = question.split("{}")
    if after.startswith(devices) or rng.random() < 0.3:
        device = ""
    else:
        device = rng.choice(devices)
    owner = "" if re.search(r"\b(a|the|my|this)\s$", before) else rng.choice(OWNERS)
    return f"{owner}{name}{device}"


def vary(rng: random.Random, question: str) -> str:
    question = rng.choice(PREFIXES) + question + rng.choice(SUFFIXES)
    return misspell(rng, question) if rng.random() < 0.15 else question
