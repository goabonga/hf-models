# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

import pytest
import torch
from steering import captured, directions, steered
from torch import Tensor, nn


class Attention(nn.Module):
    def forward(self, hidden_states: Tensor) -> Tensor:
        return hidden_states


class Layer(nn.Module):
    def __init__(self, by_name: bool) -> None:
        super().__init__()
        self.self_attn = Attention()
        self.by_name = by_name

    def forward(self, hidden: Tensor) -> Tensor:
        if self.by_name:
            return self.self_attn(hidden_states=hidden)
        return self.self_attn(hidden)


@pytest.fixture(params=[True, False], ids=["by name", "by position"])
def layers(request: pytest.FixtureRequest) -> nn.ModuleList:
    return nn.ModuleList([Layer(request.param), Layer(request.param)])


def test_the_last_token_of_each_prompt_is_captured(layers: nn.ModuleList) -> None:
    hidden = torch.arange(12.0).reshape(2, 3, 2)
    with captured(layers) as seen:
        assert layers[1](hidden).equal(hidden)
    assert seen.keys() == {1}
    assert seen[1].equal(hidden[:, -1])


def test_a_direction_goes_from_the_answered_to_the_refused() -> None:
    refused = {0: torch.tensor([[2.0, 0.0], [4.0, 0.0]])}
    answered = {0: torch.tensor([[1.0, 1.0]])}
    assert directions(refused, answered)[0].tolist() == [2.0, -1.0]


def test_only_the_chosen_layers_are_steered(layers: nn.ModuleList) -> None:
    hidden = torch.ones(1, 2, 2)
    vectors = {0: torch.tensor([4.0, 0.0]), 1: torch.tensor([4.0, 0.0])}
    with steered(layers, vectors, {1: 0.25}):
        assert layers[0](hidden).equal(hidden)
        assert layers[1](hidden).tolist() == [[[0.0, 1.0], [0.0, 1.0]]]


def test_the_model_is_left_as_it_was(layers: nn.ModuleList) -> None:
    hidden = torch.ones(1, 1, 2)
    with pytest.raises(RuntimeError), steered(layers, {0: torch.ones(2)}, {0: 1.0}):
        raise RuntimeError
    assert layers[0](hidden).equal(hidden)
