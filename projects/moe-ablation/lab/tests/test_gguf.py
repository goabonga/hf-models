# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

import sys
from pathlib import Path

import pytest
import torch
from gguf import Gguf, table

# Stands for the engine: answers the commands without a model, and says how it is steered.
FAKE = """#!{python}
import json, sys
import numpy
steering = "no"
print(json.dumps({{"ready": True}}), flush=True)
for line in sys.stdin:
    asked = json.loads(line)
    answer = {{"ok": True}}
    if asked["do"] == "steer":
        path = asked.get("vectors")
        steering = str(numpy.fromfile(path, "f4").tolist()) if path else "no"
    elif asked["do"] == "answers":
        answer = {{"answers": [steering for _ in asked["prompts"]]}}
    elif asked["do"] == "chat":
        print(json.dumps({{"piece": "one"}}), flush=True)
        # Waits to be stopped when the conversation says so.
        stopped = asked["messages"] == ["wait"] and sys.stdin.readline()
        answer = {{"end": "stopped" if stopped else "stop"}}
    elif "fail" in asked.get("prompts", []):
        answer = {{"error": "it failed"}}
    elif asked["do"] == "states":
        numpy.arange(len(asked["prompts"]) * 6, dtype="f4").tofile(asked["output"])
        answer = {{"layers": 3, "hidden": 2}}
    print(json.dumps(answer), flush=True)
"""


@pytest.fixture
def model(tmp_path: Path) -> Gguf:
    engine = tmp_path / "engine"
    engine.write_text(FAKE.format(python=sys.executable))
    engine.chmod(0o755)
    return Gguf(tmp_path / "model.gguf", engine)


def test_the_states_are_sorted_by_layer(model: Gguf) -> None:
    states = model.states(["a", "b"])
    assert states.keys() == {0, 1, 2}
    assert states[1].tolist() == [[2.0, 3.0], [8.0, 9.0]]


def test_the_steering_is_subtracted_then_removed(model: Gguf) -> None:
    vectors = {index: torch.tensor([1.0, 2.0]) for index in range(3)}
    with model.steered(vectors, {2: 0.5}):
        assert model.answers(["a"], 1) == ["[0.0, 0.0, -0.5, -1.0, 0.0, 0.0]"]
    assert model.answers(["a"], 1) == ["no"]


def test_an_error_of_the_engine_is_raised(model: Gguf) -> None:
    with pytest.raises(RuntimeError, match="it failed"):
        model.states(["fail"])


def test_the_first_layer_cannot_be_steered() -> None:
    with pytest.raises(ValueError, match="1 to 2"):
        table({0: torch.ones(2)}, {0: 1.0}, 2, 2)


def test_an_answer_comes_in_parts(model: Gguf) -> None:
    assert list(model.chat(["go"], 9, 0.0)) == ["one", {"end": "stop"}]


@pytest.mark.parametrize("message", ["wait", "go"], ids=["while it answers", "once it has ended"])
def test_a_stopped_answer_leaves_the_engine_ready(model: Gguf, message: str) -> None:
    answer = model.chat([message], 9, 0.0)
    assert next(answer) == "one"
    answer.close()
    assert model.answers(["a"], 1) == ["no"]
