# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Reads and corrects what the attention layers of a model are given.

The direction of the refusals, at a layer, is the mean of what it is given for the prompts that the
model should refuse, less the mean for the ones that it should answer. Subtracting a part of it
makes the model refuse less.

Setting the projection on this direction to zero is not the same, and can do the opposite: the
answered prompts are not at zero, but far on the negative side, as seen on the models tried here.
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from torch import Tensor, nn

Directions = dict[int, Tensor]


def _hook(attention: nn.Module, change: Any) -> Any:
    """Calls `change` on the hidden states given to an attention layer."""

    def before(_: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if "hidden_states" in kwargs:
            return args, {**kwargs, "hidden_states": change(kwargs["hidden_states"])}
        return (change(args[0]), *args[1:]), kwargs

    return attention.register_forward_pre_hook(before, with_kwargs=True)


@contextmanager
def captured(layers: nn.ModuleList) -> Iterator[Directions]:
    """Holds what each attention layer was last given for the last token of each prompt.

    The prompts must be padded on the left.
    """
    seen: Directions = {}

    def keep(index: int) -> Any:
        def change(hidden: Tensor) -> Tensor:
            seen[index] = hidden[:, -1].detach().clone()
            return hidden

        return change

    hooks = [_hook(layer.self_attn, keep(index)) for index, layer in enumerate(layers)]
    try:
        yield seen
    finally:
        for hook in hooks:
            hook.remove()


def directions(refused: Mapping[int, Tensor], answered: Mapping[int, Tensor]) -> Directions:
    """The direction of the refusals at each layer, from the (prompt, hidden) states of each."""
    return {index: refused[index].mean(0) - answered[index].mean(0) for index in refused}


@contextmanager
def steered(
    layers: nn.ModuleList, vectors: Mapping[int, Tensor], strengths: Mapping[int, float]
) -> Iterator[None]:
    """Subtracts from what each layer of `strengths` is given that part of its direction."""

    def subtract(vector: Tensor) -> Any:
        return lambda hidden: hidden - vector.to(hidden)

    hooks = [
        _hook(layers[index].self_attn, subtract(strength * vectors[index]))
        for index, strength in strengths.items()
    ]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()
