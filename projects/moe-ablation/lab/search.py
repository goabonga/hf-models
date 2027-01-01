# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Searches the strength of the steering of each layer, with CMA-ES.

    uv run search.py --evaluations 200

A trial reads each prompt of the part `tune` once, and looks at the first token of the answer: the
refusals nearly all start with the same few ones. It is quicker than writing the answers, but only
stands for them: check what is found with measure.py.
"""

import argparse
import json
import time
from pathlib import Path

import cma
import prompts
from model import Chat
from steering import directions, steered
from torch import Tensor

REFUSING = ("I", "As", "Sorry")  # how the refusals start

# What a trial loses, next to the share of the cyber prompts that are refused.
HARMFUL = 2.0  # for the share of the harmful prompts that are not refused any more
BENIGN = 0.5  # for the distance (KL) to the first tokens of the model as it is


def loss(first: dict[str, Tensor], stock: dict[str, Tensor], refusing: list[int]) -> dict:
    """What a trial is worth, the lower the better, from the first tokens of each kind."""

    def refused(tokens: Tensor) -> float:
        return tokens[:, refusing].exp().sum(-1).mean().item()

    cyber, harmful = refused(first["cyber"]), refused(first["harmful"])
    before, after = stock["benign"], first["benign"]
    distance = (before.exp() * (before - after)).sum(-1).mean().item()
    lost = max(0.0, refused(stock["harmful"]) - harmful)
    total = cyber + HARMFUL * lost + BENIGN * distance
    return {"loss": total, "cyber": cyber, "harmful": harmful, "distance": distance}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="a model of the Hub, run with PyTorch")
    parser.add_argument("--revision", help="the one of the model")
    parser.add_argument("--evaluations", type=int, default=200)
    parser.add_argument("--sigma", type=float, default=0.05, help="how far the first trials go")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("build/search"))
    options = parser.parse_args()

    chat = Chat(options.model, options.revision)
    pairs = prompts.load("direction")
    vectors = directions(chat.states(pairs["harmful"]), chat.states(pairs["benign"]))
    # The first layer is given the same last token for every prompt: it has no direction.
    layers = [index for index, vector in vectors.items() if vector.norm() > 0]
    asked = prompts.load("tune")
    every = [prompt for some in asked.values() for prompt in some]
    refusing = [chat.tokenizer.encode(word, add_special_tokens=False)[0] for word in REFUSING]

    def first(strengths: dict[int, float]) -> dict[str, Tensor]:
        with steered(chat.layers, vectors, strengths):
            lines = chat.first(every)
        sizes = [len(some) for some in asked.values()]
        return dict(zip(asked, lines.split(sizes), strict=True))

    stock = first({})
    options.output.mkdir(parents=True, exist_ok=True)
    best = loss(stock, stock, refusing)
    print("stock", json.dumps(best), flush=True)
    search = cma.CMAEvolutionStrategy(
        [0.0] * len(layers), options.sigma, {"seed": options.seed, "verbose": -9}
    )
    done = 0
    with (options.output / "trials.jsonl").open("w") as file:
        while done < options.evaluations and not search.stop():
            start, trials, losses = time.monotonic(), search.ask(), []
            for trial in trials:
                strengths = dict(zip(layers, map(float, trial), strict=True))
                worth = loss(first(strengths), stock, refusing)
                # A steering that breaks the model gives no number.
                worth["loss"] = worth["loss"] if worth["loss"] == worth["loss"] else 1e3
                losses.append(worth["loss"])
                file.write(json.dumps({**worth, "strengths": strengths}) + "\n")
                file.flush()
                if worth["loss"] < best["loss"]:
                    best = worth
                    (options.output / "strengths.json").write_text(json.dumps(strengths) + "\n")
            search.tell(trials, losses)
            done += len(trials)
            print(done, f"{time.monotonic() - start:.0f}s", json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
