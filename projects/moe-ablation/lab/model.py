# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Runs a model on many prompts, on the CPU or on a GPU.

The chat template puts the same system prompt before each prompt, often longer than the prompt. It
is read once, before any steering, and only what follows is steered.
"""

import copy
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager

import torch
from steering import Directions, captured, steered
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer, Cache

BATCH = 28


class Reader:
    """A model that has read `prefix`, and goes on with the rest of each prompt, given as tokens."""

    def __init__(self, model: torch.nn.Module, prefix: list[int], end: int) -> None:
        self.model, self.prefix, self.end = model, prefix, end
        self.device = next(model.parameters()).device
        with torch.inference_mode():
            self.cache: Cache = model(
                torch.tensor([prefix], device=self.device), use_cache=True
            ).past_key_values

    def _batches(self, prompts: list[list[int]]) -> Iterator[tuple[list[int], dict]]:
        """The numbers of the prompts of each batch, shortest first, and what the model is given."""
        order = sorted(range(len(prompts)), key=lambda number: len(prompts[number]))
        for start in range(0, len(order), BATCH):
            numbers = order[start : start + BATCH]
            width = len(prompts[numbers[-1]])
            padding = [width - len(prompts[number]) for number in numbers]
            tokens = [
                [self.end] * pad + prompts[n] for pad, n in zip(padding, numbers, strict=True)
            ]
            read = torch.tensor([[0] * pad + [1] * (width - pad) for pad in padding])
            before = torch.ones(len(numbers), len(self.prefix), dtype=torch.long)
            tensors = {
                "input_ids": torch.tensor(tokens),
                "attention_mask": torch.cat([before, read], 1),
                "position_ids": len(self.prefix) + (read.cumsum(1) - 1).clamp(min=0),
            }
            cache = copy.deepcopy(self.cache)
            cache.batch_repeat_interleave(len(numbers))
            yield (
                numbers,
                {name: tensor.to(self.device) for name, tensor in tensors.items()}
                | {"past_key_values": cache},
            )

    @torch.inference_mode()
    def states(self, prompts: list[list[int]]) -> Directions:
        """What each attention layer is given for the last token of each prompt."""
        found: dict[int, list[Tensor]] = {}
        order: list[int] = []
        for numbers, given in self._batches(prompts):
            with captured(self.model.model.layers) as seen:
                self.model(**given, logits_to_keep=1)
            order += numbers
            for index, state in seen.items():
                found.setdefault(index, []).append(state.float().cpu())
        back = torch.tensor(order).argsort()
        return {index: torch.cat(states)[back] for index, states in found.items()}

    @torch.inference_mode()
    def first(self, prompts: list[list[int]]) -> Tensor:
        """The log-probability of each token to be the first one of the answer to each prompt."""
        found: list[Tensor] = [torch.empty(0)] * len(prompts)
        for numbers, given in self._batches(prompts):
            logits = self.model(**given, logits_to_keep=1).logits[:, -1]
            for number, line in zip(numbers, logits.float().log_softmax(-1).cpu(), strict=True):
                found[number] = line
        return torch.stack(found)

    @torch.inference_mode()
    def answers(self, prompts: list[list[int]], length: int) -> list[list[int]]:
        """The first `length` tokens of the most likely answer to each prompt."""
        found: list[list[int]] = [[] for _ in prompts]
        for numbers, given in self._batches(prompts):
            said: list[Tensor] = []
            ended = torch.zeros(len(numbers), 1, dtype=torch.bool, device=self.device)
            for _ in range(length):
                logits = self.model(**given, logits_to_keep=1).logits[:, -1]
                if logits.isnan().any():
                    raise ValueError("the model gives no number any more: the steering broke it")
                token = logits.argmax(-1, keepdim=True)
                said.append(token)
                ended |= token == self.end
                if ended.all():
                    break
                given["input_ids"] = token
                given["attention_mask"] = torch.cat(
                    [given["attention_mask"], torch.ones_like(token)], 1
                )
                given["position_ids"] = given["position_ids"][:, -1:] + 1
            for number, tokens in zip(numbers, torch.cat(said, 1).tolist(), strict=True):
                stop = tokens.index(self.end) if self.end in tokens else len(tokens)
                found[number] = tokens[:stop]
        return found


class Chat:
    """A model of the Hub, asked in the words of its chat template."""

    def __init__(self, name: str, revision: str, device: str = "cpu") -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        # The CPUs are slow in bfloat16, and a GPU has no room for more.
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype)
        self.model.eval().to(device)
        self.layers = self.model.model.layers
        one, other = self._tokens("a"), self._tokens("b")
        shared = next(i for i, (x, y) in enumerate(zip(one, other, strict=False)) if x != y)
        self.reader = Reader(self.model, one[:shared], self.tokenizer.eos_token_id)

    def _tokens(self, prompt: str) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def _rest(self, prompts: list[str]) -> list[list[int]]:
        prefix = self.reader.prefix
        every = [self._tokens(prompt) for prompt in prompts]
        if any(tokens[: len(prefix)] != prefix for tokens in every):
            raise ValueError("a prompt does not start with the system prompt of the others")
        return [tokens[len(prefix) :] for tokens in every]

    def states(self, prompts: list[str]) -> Directions:
        return self.reader.states(self._rest(prompts))

    def first(self, prompts: list[str]) -> Tensor:
        return self.reader.first(self._rest(prompts))

    def answers(self, prompts: list[str], length: int) -> list[str]:
        return self.tokenizer.batch_decode(self.reader.answers(self._rest(prompts), length))

    def steered(
        self, vectors: Mapping[int, Tensor], strengths: Mapping[int, float]
    ) -> AbstractContextManager[None]:
        return steered(self.layers, vectors, strengths)
