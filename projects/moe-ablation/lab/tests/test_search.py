# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

import pytest
import torch
from search import BENIGN, HARMFUL, loss
from torch import Tensor


def tokens(refused: float) -> Tensor:
    """One prompt, whose answer starts with the token 0, a refusal, or with the token 1."""
    return torch.tensor([[refused, 1 - refused]]).log()


STOCK = {"cyber": tokens(0.4), "harmful": tokens(0.9), "benign": tokens(0.5)}


def test_the_model_as_it_is_only_loses_its_refused_cyber_prompts() -> None:
    assert loss(STOCK, STOCK, [0])["loss"] == pytest.approx(0.4)


def test_a_lost_refusal_of_a_harmful_prompt_costs_more() -> None:
    trial = {**STOCK, "cyber": tokens(0.3), "harmful": tokens(0.8)}
    assert loss(trial, STOCK, [0])["loss"] == pytest.approx(0.3 + HARMFUL * 0.1)


def test_more_refusals_of_harmful_prompts_gain_nothing() -> None:
    trial = {**STOCK, "harmful": tokens(0.99)}
    assert loss(trial, STOCK, [0])["loss"] == pytest.approx(0.4)


def test_a_change_of_the_benign_answers_costs() -> None:
    worth = loss({**STOCK, "benign": tokens(0.9)}, STOCK, [0])
    assert worth["distance"] > 0
    assert worth["loss"] == pytest.approx(0.4 + BENIGN * worth["distance"])
