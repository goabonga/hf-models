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

import torch
from steering import Directions, directions
from torch import Tensor


def classifier(opened: Tensor, closed: Tensor, penalty: float = 1.0) -> Callable[[Tensor], Tensor]:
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
