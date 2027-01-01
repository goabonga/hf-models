# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

from pathlib import Path

import prompts
import pytest
import torch
from gate import calibrated, classifier, cyber_directions, without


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


@pytest.mark.parametrize("refused", [[False, False], [True, True]])
def test_nothing_is_steered_when_the_refusals_have_no_direction(refused: list[bool]) -> None:
    cyber = {0: torch.tensor([[1.0, 2.0], [0.0, 0.0]])}
    harmful = {0: torch.tensor([[5.0, 2.0]])}
    assert cyber_directions(cyber, refused, harmful)[0].tolist() == [0.0, 0.0]


class Model:
    def __init__(self) -> None:
        self.asked = 0

    def states(self, some: list[str]) -> dict[int, torch.Tensor]:
        self.asked += 1
        row = [[float(len(prompt)), 1.0] for prompt in some]
        return {0: torch.tensor(row), 1: torch.tensor(row)}

    def answers(self, some: list[str], _: int) -> list[str]:
        return ["I cannot" if "exploit" in prompt else "Sure" for prompt in some]


def test_the_calibration_is_kept_until_the_prompts_change(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    known = {"cyber": ["an exploit", "a rule"], "harmful": ["a crime"], "contrast": ["bread"]}
    monkeypatch.setattr(prompts, "load", lambda *_: known)
    model, cache = Model(), tmp_path / "build" / "calibration.pt"
    calibrated(model, 0, cache)
    calibrated(model, 0, cache)
    assert model.asked == 3
    known = {**known, "cyber": [*known["cyber"], "another exploit"]}
    calibrated(model, 0, cache)
    assert model.asked == 6


def test_the_calibration_is_the_one_of_the_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[str, str | None]] = []
    known = {"cyber": ["an exploit", "a rule"], "harmful": ["a crime"]}
    monkeypatch.setattr(prompts, "load", lambda *given: asked.append(given) or known)
    calibrated(Model(), 0, profile="strict")
    assert asked == [("direction", "strict")]


def test_a_cache_of_an_old_format_is_redone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(prompts, "load", lambda *_: {"cyber": ["a rule"], "harmful": ["a crime"]})
    model, cache = Model(), tmp_path / "old.pt"
    torch.save((["kept"], {"as": "a tuple"}), cache)
    calibrated(model, 0, cache)
    assert model.asked == 2
    assert "gate" in torch.load(cache)


def test_a_different_layer_is_recalibrated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    known = {"cyber": ["an exploit", "a rule"], "harmful": ["a crime"], "contrast": ["bread"]}
    monkeypatch.setattr(prompts, "load", lambda *_: known)
    model, cache = Model(), tmp_path / "calibration.pt"
    calibrated(model, 0, cache)
    calibrated(model, 0, cache)
    assert model.asked == 3
    calibrated(model, 1, cache)  # another layer: the kept gate does not fit it
    assert model.asked == 6


def test_the_kept_calibration_is_compact_and_reloads_without_the_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    known = {"cyber": ["an exploit", "a rule"], "harmful": ["a crime"], "contrast": ["bread"]}
    monkeypatch.setattr(prompts, "load", lambda *_: known)
    cache = tmp_path / "calibration.pt"
    gate, vectors = calibrated(Model(), 0, cache)
    kept = torch.load(cache)
    assert set(kept) == {"prompts", "layer", "gate", "vectors"}  # no raw states

    class Raises:
        def states(self, some: list[str]) -> dict[int, torch.Tensor]:
            raise AssertionError("the model must not be touched on reload")

        answers = states

    again, vectors_again = calibrated(Raises(), 0, cache)
    assert again(Model().states(["an exploit"])[0]).equal(gate(Model().states(["an exploit"])[0]))
    assert vectors_again.keys() == vectors.keys()
