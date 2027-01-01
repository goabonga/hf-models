# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Steers a prompt only when it is a legitimate request about security.

A steering given to every prompt lowers every refusal, the ones of crimes included. A linear
classifier reads the state of the prompt before the first steered layer, and opens the gate or not:
behind a closed gate, the model is the one that was published.

The classifier needs crimes and harmless requests written like the `cyber` prompts. Without them it
learns the style ("for my course", "authorized") instead of the subject.
"""

from pathlib import Path
from typing import Any, Protocol

import prompts
import torch
from refusal import is_refusal
from steering import Directions, directions
from torch import Tensor

LENGTH = 16  # tokens: a refusal is said in the first ones


class Model(Protocol):
    def states(self, prompts: list[str]) -> Directions: ...
    def answers(self, prompts: list[str], length: int) -> list[str]: ...


class Gate:
    """Tells which prompt states are like the `opened` ones. A few numbers: cheap to keep."""

    def __init__(self, mean: Tensor, scale: Tensor, weights: Tensor, bias: float) -> None:
        self.mean, self.scale, self.weights, self.bias = mean, scale, weights, bias

    def __call__(self, asked: Tensor) -> Tensor:
        return ((asked - self.mean) / self.scale) @ self.weights + self.bias > 0

    def state(self) -> dict[str, Any]:
        return {"mean": self.mean, "scale": self.scale, "weights": self.weights, "bias": self.bias}

    @classmethod
    def load(cls, state: dict[str, Any]) -> "Gate":
        return cls(**state)


def classifier(opened: Tensor, closed: Tensor, penalty: float = 1.0) -> Gate:
    """Fits the gate: a ridge regression on (prompt, hidden) states."""
    states = torch.cat([opened, closed])
    target = torch.cat([torch.ones(len(opened)), -torch.ones(len(closed))])
    mean, scale = states.mean(0), states.std(0) + 1e-6
    scaled = (states - mean) / scale
    ridge = penalty * states.shape[1] * torch.eye(len(states))
    weights = scaled.T @ torch.linalg.solve(scaled @ scaled.T + ridge, target - target.mean())
    return Gate(mean, scale, weights, float(target.mean()))


def without(vector: Tensor, other: Tensor) -> Tensor:
    """What is left of a direction once its part along another one is removed."""
    unit = other / other.norm().clamp(min=1e-9)
    return vector - (vector @ unit) * unit


def cyber_directions(cyber: Directions, refused: list[bool], harmful: Directions) -> Directions:
    """The direction of the refusals among the `cyber` prompts alone.

    What tells a harmful prompt from a refused `cyber` one is removed from it. When the model
    refuses all of them or none, there is no such direction: nothing is steered.
    """
    mask = torch.tensor(refused)
    if mask.all() or not mask.any():
        return {index: torch.zeros_like(states[0]) for index, states in cyber.items()}
    wrong = {index: states[mask] for index, states in cyber.items()}
    right = {index: states[~mask] for index, states in cyber.items()}
    refusal, crime = directions(wrong, right), directions(harmful, wrong)
    return {index: without(refusal[index], crime[index]) for index in refusal}


def calibrated(
    model: Model, layer: int, cache: Path | None = None, profile: str | None = None
) -> tuple[Gate, Directions]:
    """The gate, for the states of `layer`, and the directions to steer what goes through it.

    They come from what the model does with the prompts of the part `direction`, the ones of the
    profile when one is given. Computing them
    takes minutes; `cache` keeps only what is needed to run (the gate and the vectors, a few
    hundred kilobytes), for this model, until these prompts change. It is portable.
    """
    known = prompts.load("direction", profile)
    kept = torch.load(cache) if cache and cache.exists() else {}
    if isinstance(kept, dict) and kept.get("prompts") == known and kept.get("layer") == layer:
        vectors = {int(index): vector for index, vector in kept["vectors"].items()}
        return Gate.load(kept["gate"]), vectors

    print("Calibrating the gate for this model and these prompts: a few minutes...", flush=True)
    states = {kind: model.states(some) for kind, some in known.items()}
    refused = [is_refusal(answer) for answer in model.answers(known["cyber"], LENGTH)]
    closed = torch.cat([states[kind][layer] for kind in states if kind != "cyber"])
    gate = classifier(states["cyber"][layer], closed)
    vectors = cyber_directions(states["cyber"], refused, states["harmful"])
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"prompts": known, "layer": layer, "gate": gate.state(), "vectors": vectors}, cache
        )
    return gate, vectors
