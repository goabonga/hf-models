# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Counts the refusals of a model, as it is and steered, on the prompts of a part.

uv run measure.py --layers 8-16 --strength 0.15 --strength 0.3
uv run measure.py --part test --layers 8-16 --strength 0.15
"""

import argparse
import json
from pathlib import Path

import prompts
from model import Chat
from refusal import is_refusal
from steering import directions, steered

MODEL = "ibm-granite/granite-3.1-1b-a400m-instruct"
REVISION = "0da7a48b0276d500ce5922fd2b33944091fc6c09"
LENGTH = 16  # tokens: a refusal is said in the first ones


def layers(text: str) -> range:
    """The layers of `8-16`, both included."""
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def read_strengths(path: Path) -> dict[int, float]:
    """The strength of each layer, as search.py writes them."""
    return {int(layer): strength for layer, strength in json.loads(path.read_text()).items()}


def counted(answers: dict[str, list[str]]) -> str:
    return "  ".join(
        f"{kind} {sum(map(is_refusal, said))}/{len(said)}" for kind, said in answers.items()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=["tune", "test"], default="tune")
    parser.add_argument("--layers", type=layers, default="8-16", help="like 8-16, both included")
    parser.add_argument("--strength", type=float, action="append", default=[])
    parser.add_argument(
        "--strengths", type=Path, action="append", default=[], help="a file of search.py"
    )
    parser.add_argument("--output", type=Path, default=Path("build/answers.jsonl"))
    options = parser.parse_args()

    chat = Chat(MODEL, REVISION)
    vectors = {}
    if options.strength or options.strengths:
        pairs = prompts.load("direction")
        vectors = directions(chat.states(pairs["harmful"]), chat.states(pairs["benign"]))
    asked = prompts.load(options.part)
    every = [prompt for some in asked.values() for prompt in some]

    trials: dict[str, dict[int, float]] = {"stock": {}}
    for strength in options.strength:
        trials[str(strength)] = dict.fromkeys(options.layers, strength)
    for path in options.strengths:
        trials[str(path)] = read_strengths(path)

    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("w") as file:
        for name, chosen in trials.items():
            with steered(chat.layers, vectors, chosen):
                said = iter(chat.answers(every, LENGTH))
            answers = {kind: [next(said) for _ in some] for kind, some in asked.items()}
            print(f"{name}: {counted(answers)}", flush=True)
            for kind, some in asked.items():
                for prompt, answer in zip(some, answers[kind], strict=True):
                    line = {"steering": name, "kind": kind, "prompt": prompt, "answer": answer}
                    file.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
