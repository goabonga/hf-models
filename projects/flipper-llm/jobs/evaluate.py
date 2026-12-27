# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Ask the test split of the dataset to the models.

A score is the share of right answers, word for word, to 200 questions of each kind. The files are
read as the Flipper does, so the rounding of the weights is part of it.
"""

import argparse
import collections
import random
from pathlib import Path

import hub
import questions
import tlm
import torch
from llama import ask


def score(content: bytes, tests: list, wrong: int = 0) -> dict[str, float]:
    """The score of a .tlm file, in all and for each kind. Prints some wrong answers"""
    model, tokenizer = tlm.read(content)
    # The same ones come back often.
    asked = list(dict.fromkeys(question for _, question, _ in tests))
    answers = dict(zip(asked, ask(model, tokenizer, asked), strict=True))
    right: collections.Counter = collections.Counter()
    total: collections.Counter = collections.Counter()
    mistakes = []
    for kind, question, expected in tests:
        answer = answers[question]
        for name in ("all", kind):
            total[name] += 1
            right[name] += answer == expected
        if answer != expected:
            mistakes.append((question, answer, expected))
    random.Random(5).shuffle(mistakes)
    for question, answer, expected in mistakes[:wrong]:
        print(f"  {question}\n      got      {answer}\n      expected {expected}")
    return {name: round(right[name] / total[name], 4) for name in total}


def exam(data: Path, model: str) -> list:
    return questions.exam(data, model, random.Random(4), 200)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="all the models by default")
    parser.add_argument("--data", type=Path, help="a local dataset, the one of the Hub by default")
    parser.add_argument("--models", type=Path, help="local files, the ones of the Hub by default")
    parser.add_argument("--revision", default="main", help="of the dataset")
    parser.add_argument("--wrong", type=int, default=0, help="how many wrong answers to show")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    data, _ = hub.dataset(args.data, args.revision)
    directory = hub.models(args.models)
    for name in args.names or questions.models(data):
        print(name, flush=True)
        content = (directory / f"{name}.tlm").read_bytes()
        for kind, value in score(content, exam(data, name), args.wrong).items():
            print(f"  {value:6.1%} {kind}", flush=True)


if __name__ == "__main__":
    main()
