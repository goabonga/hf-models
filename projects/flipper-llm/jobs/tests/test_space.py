# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""The Space has its own reader of the models, for it not to need PyTorch."""

import collections
import re
from pathlib import Path

import app
import gradio
import model
import pytest
import tlm
import torch
from llama import Llama, Tokenizer

QUESTIONS = ["which pin is ground", "is it 5 volts", "ground pin", "what"]


@pytest.fixture
def content() -> bytes:
    torch.manual_seed(1)
    tokenizer = Tokenizer(collections.Counter(QUESTIONS), 40)
    llama = Llama(16, 32, 2, 4, 2, len(tokenizer.pieces))
    with torch.no_grad():
        for part in llama.parts():
            # Larger weights, for the answers to differ.
            part.mul_(20 if part.dim() == 2 and part.shape[0] > 2 else 1)
    return tlm.convert(llama.dump(), tokenizer.dump())


def test_the_space_reads_and_runs_a_model_like_the_training(content: bytes) -> None:
    llama, tokenizer = tlm.read(content)
    read = model.Model(content)
    found = set()
    for question in QUESTIONS:
        tokens = tokenizer.encode(question)
        assert read.encode(question) == tokens
        for length in range(1, len(tokens) + 1):
            with torch.no_grad():
                expected = llama(torch.tensor([tokens[:length]]))[0, -1].argmax().item()
            assert read.next(tokens[:length]) == expected
            found.add(expected)
    assert len(found) > 5


def test_the_space_asks_the_files(
    content: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("b.tlm", "A.tlm", "README.md"):
        (tmp_path / name).write_bytes(content)
    monkeypatch.setenv("MODELS", str(tmp_path))
    assert app.models() == ["A", "b"]
    expected = model.Model(content).answer("ground pin")
    assert app.answer(["A", "  Ground   PIN "]) == expected
    with pytest.raises(gradio.Error):
        app.answer(["../A", "ground pin"])


def test_the_space_runs_the_tested_gradio() -> None:
    card = (Path(app.__file__).parent / "README.md").read_text()
    assert re.search(r"^sdk_version: (.+)$", card, re.M)[1] == gradio.__version__
