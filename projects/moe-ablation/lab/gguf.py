# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Runs a quantized model (GGUF) with llama.cpp, with the methods of model.Chat.

It is for the models that are too big for PyTorch on a computer. engine/engine.cpp does the work,
in a process of its own: `make engine` builds it.

The states are the ones that each layer gives, where Chat reads the ones that its attention is
given, and the steering is subtracted there too. It adds up from a layer to the next: the
strengths are smaller than the ones of Chat, and the directions of one are not for the other.
"""

import json
import subprocess
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import numpy
import torch
from steering import Directions
from torch import Tensor

ENGINE = Path(__file__).parent / "build" / "engine"


def table(
    vectors: Mapping[int, Tensor], strengths: Mapping[int, float], layers: int, hidden: int
) -> numpy.ndarray:
    """What the engine adds to each layer, from the layer 1 on."""
    if not all(1 <= index <= layers for index in strengths):
        raise ValueError(f"only the layers 1 to {layers} can be steered")
    added = numpy.zeros((layers, hidden), dtype=numpy.float32)
    for index, strength in strengths.items():
        added[index - 1] = -strength * vectors[index].numpy()
    return added


class Gguf:
    def __init__(self, path: Path, engine: Path = ENGINE, context: int = 8192) -> None:
        self.process = subprocess.Popen(
            [engine, path, str(context)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        self._answer()

    def _answer(self) -> dict[str, Any]:
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("the engine stopped")
        answer = json.loads(line)
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer

    def _ask(self, what: str, **options: Any) -> None:
        self.process.stdin.write(json.dumps({"do": what, **options}) + "\n")
        self.process.stdin.flush()

    def _do(self, what: str, **options: Any) -> dict[str, Any]:
        self._ask(what, **options)
        return self._answer()

    def states(self, prompts: list[str]) -> Directions:
        """What each layer but the last one gives for the last token of each prompt."""
        with tempfile.NamedTemporaryFile() as file:
            shape = self._do("states", prompts=prompts, output=file.name)
            found = numpy.fromfile(file.name, dtype=numpy.float32)
        found = found.reshape(len(prompts), shape["layers"], shape["hidden"])
        return {index: torch.from_numpy(found[:, index]) for index in range(shape["layers"])}

    def answers(self, prompts: list[str], length: int) -> list[str]:
        return self._do("answers", prompts=prompts, length=length)["answers"]

    def chat(
        self, messages: list[dict[str, str]], length: int, temperature: float
    ) -> Iterator[str | dict[str, Any]]:
        """The parts of the next message, then how it ended. Closing it stops the model."""
        self._ask("chat", messages=messages, length=length, temperature=temperature)
        ended = False
        try:
            while not ended:
                answer = self._answer()
                ended = "piece" not in answer
                yield answer if ended else answer["piece"]
        except RuntimeError:
            ended = True
            raise
        finally:
            if not ended:
                self._stop()

    def _stop(self) -> None:
        self._ask("stop")
        while "piece" in (answer := self._answer()):
            pass
        if answer["end"] != "stopped":
            # The answer ended just before: the engine takes the line for a command.
            with suppress(RuntimeError):
                self._answer()

    @contextmanager
    def steered(
        self, vectors: Mapping[int, Tensor], strengths: Mapping[int, float]
    ) -> Iterator[None]:
        if not strengths:
            yield
            return
        with tempfile.NamedTemporaryFile() as file:
            # The last layer is not steered: its states are not read.
            added = table(vectors, strengths, len(vectors) - 1, len(next(iter(vectors.values()))))
            numpy.concatenate([added, numpy.zeros_like(added[:1])]).tofile(file.name)
            self._do("steer", vectors=file.name)
        try:
            yield
        finally:
            self._do("steer")
