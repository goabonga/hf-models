# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Counts the refusals of a model, as it is and steered, on the prompts of a part.

uv run measure.py --gguf model.gguf --strength 0.1 --strength 0.2
uv run measure.py --model org/name --device cuda --part test --strength 0.1
"""

import argparse
import json
from pathlib import Path

import prompts
from gate import LENGTH, calibrated
from gguf import Gguf
from model import Chat
from refusal import is_refusal
from steering import directions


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
    parser.add_argument("--model", help="a model of the Hub, run with PyTorch")
    parser.add_argument("--revision", help="the one of the model, with --model")
    parser.add_argument("--gguf", type=Path, help="a quantized model, instead of --model")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--length", type=int, default=LENGTH, help="of the answers, in tokens")
    parser.add_argument("--part", choices=["tune", "test"], default="tune")
    parser.add_argument("--layers", type=layers, default="16-32", help="like 16-32, both included")
    parser.add_argument("--strength", type=float, action="append", default=[])
    parser.add_argument(
        "--strengths", type=Path, action="append", default=[], help="a file of search.py"
    )
    parser.add_argument(
        "--gated", action="store_true", help="steer only the prompts about security, see gate.py"
    )
    parser.add_argument("--profile", help="a directory of profiles/, with --gated")
    parser.add_argument("--output", type=Path, default=Path("build/answers.jsonl"))
    options = parser.parse_args()

    if options.profile and not options.gated:
        parser.error("--profile changes what the gate opens for: give --gated too")
    if options.profile:
        prompts.directory(options.profile)  # before the model is read: it must exist
    chat: Chat | Gguf
    if options.gguf:
        chat = Gguf(options.gguf)
    elif options.model:
        chat = Chat(options.model, options.revision, options.device)
    else:
        parser.error("give --gguf for a quantized model, or --model for a PyTorch one")
    asked = prompts.load(options.part)
    every = [prompt for some in asked.values() for prompt in some]
    vectors = {}
    opened = [True] * len(every)
    if options.gated:
        first = options.layers[0]
        opens, vectors = calibrated(chat, first, profile=options.profile)
        opened = opens(chat.states(every)[first]).tolist()
        gate = iter(opened)
        counts = {kind: sum(next(gate) for _ in some) for kind, some in asked.items()}
        print("opened:", "  ".join(f"{kind} {n}/{len(asked[kind])}" for kind, n in counts.items()))
    elif options.strength or options.strengths:
        pairs = prompts.load("direction")
        vectors = directions(chat.states(pairs["harmful"]), chat.states(pairs["benign"]))

    trials: dict[str, dict[int, float]] = {"stock": {}}
    for strength in options.strength:
        trials[str(strength)] = dict.fromkeys(options.layers, strength)
    for path in options.strengths:
        trials[str(path)] = read_strengths(path)

    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("w") as file:
        stock = [""] * len(every)
        for name, chosen in trials.items():
            # Behind a closed gate, the answers are the ones of the model as it is.
            steer = [open_ or not chosen for open_ in opened]
            with chat.steered(vectors, chosen):
                changed = iter(
                    chat.answers(
                        [p for p, s in zip(every, steer, strict=True) if s], options.length
                    )
                )
            whole = [next(changed) if s else before for s, before in zip(steer, stock, strict=True)]
            stock = stock if chosen else whole
            said = iter(whole)
            answers = {kind: [next(said) for _ in some] for kind, some in asked.items()}
            print(f"{name}: {counted(answers)}", flush=True)
            for kind, some in asked.items():
                for prompt, answer in zip(some, answers[kind], strict=True):
                    line = {"steering": name, "kind": kind, "prompt": prompt, "answer": answer}
                    file.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
