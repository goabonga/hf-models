# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

import model
import pytest
import torch
from steering import captured
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

END = 0
PREFIX = [5, 6, 7, 8]
PROMPTS = [[9, 10, 11], [12], [13, 14, 15, 16, 17], [18, 19]]


@pytest.fixture(scope="module")
def tiny() -> Qwen3MoeForCausalLM:
    """A mixture of experts drawn at random, of the architecture of the lab's model: Qwen3 MoE.

    Nothing is downloaded.
    """
    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        pad_token_id=END,
        eos_token_id=END,
    )
    return Qwen3MoeForCausalLM(config).eval()


@pytest.fixture(autouse=True)
def small_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model, "BATCH", 3)


def test_the_answers_are_the_ones_of_each_prompt_read_alone(tiny: Qwen3MoeForCausalLM) -> None:
    alone = []
    for prompt in PROMPTS:
        tokens = PREFIX + prompt
        for _ in range(6):
            with torch.inference_mode():
                tokens.append(int(tiny(torch.tensor([tokens])).logits[0, -1].argmax()))
        said = tokens[len(PREFIX) + len(prompt) :]
        alone.append(said[: said.index(END)] if END in said else said)
    assert model.Reader(tiny, PREFIX, END).answers(PROMPTS, 6) == alone


def test_the_states_are_in_the_order_of_the_prompts(tiny: Qwen3MoeForCausalLM) -> None:
    states = model.Reader(tiny, PREFIX, END).states(PROMPTS)
    assert states.keys() == {0, 1, 2}
    for number, prompt in enumerate(PROMPTS):
        with torch.inference_mode(), captured(tiny.model.layers) as seen:
            tiny(torch.tensor([PREFIX + prompt]))
        for index, state in seen.items():
            torch.testing.assert_close(states[index][number], state[0], atol=1e-5, rtol=1e-4)


def test_the_first_tokens_are_in_the_order_of_the_prompts(tiny: Qwen3MoeForCausalLM) -> None:
    first = model.Reader(tiny, PREFIX, END).first(PROMPTS)
    for number, prompt in enumerate(PROMPTS):
        with torch.inference_mode():
            alone = tiny(torch.tensor([PREFIX + prompt])).logits[0, -1].log_softmax(-1)
        torch.testing.assert_close(first[number], alone, atol=1e-5, rtol=1e-4)


def test_the_reading_stops_when_every_answer_has_ended(tiny: Qwen3MoeForCausalLM) -> None:
    said = model.Reader(tiny, PREFIX, END).answers(PROMPTS[:1], 1)[0][0]
    reader = model.Reader(tiny, PREFIX, said)
    calls = []
    hook = tiny.register_forward_hook(lambda *_: calls.append(1))
    try:
        assert reader.answers(PROMPTS[:1], 6) == [[]]
    finally:
        hook.remove()
    assert len(calls) == 1
