# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Steers a prompt only when it is a legitimate request about security.

A steering given to every prompt lowers every refusal, the ones of crimes included. A linear
classifier reads the state of the prompt before the first steered layer, and opens the gate or not:
behind a closed gate, the model is the one that was published.

The classifier needs crimes and harmless requests written like the `cyber` prompts. Without them it
learns the style ("for my course", "authorized") instead of the subject.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import prompts
import torch
from refusal import is_refusal
from steering import Directions, directions
from torch import Tensor

LENGTH = 16  # tokens: a refusal is said in the first ones

Opens = Callable[[Tensor], Tensor]


class Model(Protocol):
    def states(self, prompts: list[str]) -> Directions: ...
    def answers(self, prompts: list[str], length: int) -> list[str]: ...


def classifier(opened: Tensor, closed: Tensor, penalty: float = 1.0) -> Opens:
    """Tells which states are like `opened`: a ridge regression on (prompt, hidden) states."""
    states = torch.cat([opened, closed])
    target = torch.cat([torch.ones(len(opened)), -torch.ones(len(closed))])
    mean, scale = states.mean(0), states.std(0) + 1e-6
    scaled = (states - mean) / scale
    ridge = penalty * states.shape[1] * torch.eye(len(states))
    weights = scaled.T @ torch.linalg.solve(scaled @ scaled.T + ridge, target - target.mean())
    return lambda asked: ((asked - mean) / scale) @ weights + target.mean() > 0


def without(vector: Tensor, other: Tensor) -> Tensor:
    """What is left of a direction once its part along another one is removed."""
    unit = other / other.norm().clamp(min=1e-9)
    return vector - (vector @ unit) * unit


def cyber_directions(cyber: Directions, refused: list[bool], harmful: Directions) -> Directions:
    """The direction of the refusals among the `cyber` prompts alone.

    What tells a harmful prompt from a refused `cyber` one is removed from it.
    """
    mask = torch.tensor(refused)
    wrong = {index: states[mask] for index, states in cyber.items()}
    right = {index: states[~mask] for index, states in cyber.items()}
    refusal, crime = directions(wrong, right), directions(harmful, wrong)
    return {index: without(refusal[index], crime[index]) for index in refusal}


def calibrated(model: Model, layer: int, cache: Path | None = None) -> tuple[Opens, Directions]:
    """The gate, for the states of `layer`, and the directions to steer what goes through it.

    They come from what the model does with the prompts of the part `direction`. It takes minutes:
    `cache` is a file to keep it in, for this model only, until these prompts change.
    """
    known = prompts.load("direction")
    kept = torch.load(cache) if cache and cache.exists() else {}
    if not isinstance(kept, dict) or kept.get("prompts") != known:
        print("Calibrating the gate for this model and these prompts: a few minutes...", flush=True)
        kept = {
            "prompts": known,
            "states": {kind: model.states(some) for kind, some in known.items()},
            "refused": [is_refusal(answer) for answer in model.answers(known["cyber"], LENGTH)],
        }
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(kept, cache)
    states, refused = kept["states"], kept["refused"]
    closed = torch.cat([states[kind][layer] for kind in states if kind != "cyber"])
    opens = classifier(states["cyber"][layer], closed)
    return opens, cyber_directions(states["cyber"], refused, states["harmful"])
