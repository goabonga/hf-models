# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

import torch
from gate import classifier, cyber_directions, without


def test_the_gate_opens_for_what_is_like_the_opened_states() -> None:
    torch.manual_seed(0)
    noise = torch.randn(40, 8) * 0.1
    side = torch.tensor([3.0] + [0.0] * 7)
    opens = classifier(noise[:10] + side, noise[10:20] - side)
    assert opens(noise[20:30] + side).all()
    assert not opens(noise[30:] - side).any()


def test_a_direction_loses_its_part_along_another_one() -> None:
    assert without(torch.tensor([3.0, 4.0]), torch.tensor([2.0, 0.0])).tolist() == [0.0, 4.0]
    assert without(torch.tensor([3.0, 4.0]), torch.zeros(2)).tolist() == [3.0, 4.0]


def test_the_direction_is_the_one_of_the_refused_cyber_prompts() -> None:
    cyber = {0: torch.tensor([[1.0, 2.0], [0.0, 0.0]])}
    harmful = {0: torch.tensor([[5.0, 2.0]])}
    assert cyber_directions(cyber, [True, False], harmful)[0].tolist() == [0.0, 2.0]
