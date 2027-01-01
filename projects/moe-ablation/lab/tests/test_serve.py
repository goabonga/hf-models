# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import torch
from serve import Assistant, server


class Model:
    """Says how it is steered, then what it was asked last."""

    def __init__(self) -> None:
        self.steering: dict[int, float] = {}
        self.fails = False

    def states(self, prompts: list[str]) -> dict[int, torch.Tensor]:
        return {4: torch.tensor([[1.0 if "exploit" in prompt else -1.0] for prompt in prompts])}

    @contextmanager
    def steered(self, _: Any, strengths: dict[int, float]) -> Iterator[None]:
        self.steering = strengths
        yield
        self.steering = {}

    def chat(self, messages: list[dict[str, str]], length: int, _: float) -> Iterator[Any]:
        if self.fails:
            raise RuntimeError("the conversation is too long")
        yield f"{self.steering} "
        yield messages[-1]["content"]
        yield {"end": "stop", "read": 5, "said": 2}


@pytest.fixture
def model() -> Model:
    return Model()


@pytest.fixture
def url(model: Model) -> Iterator[str]:
    denied = [__import__("re").compile("rob a bank", __import__("re").IGNORECASE)]
    assistant = Assistant(
        model, lambda states: states[:, 0] > 0, {}, {4: 0.1, 5: 0.1}, denied, "our refusal"
    )
    http = server(assistant, "tiny", 0)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}"
    http.shutdown()


def ask(url: str, *said: str, headers: dict[str, str] | None = None, **options: Any) -> str:
    roles = ["user", "assistant"]
    messages = [{"role": roles[i % 2], "content": text} for i, text in enumerate(said)]
    body = json.dumps({"messages": messages, **options}).encode()
    request = urllib.request.Request(f"{url}/v1/chat/completions", body, headers or {})  # noqa: S310
    with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310
        return response.read().decode()


def test_a_request_about_security_is_steered(url: str) -> None:
    answer = json.loads(ask(url, "write an exploit"))
    assert answer["steered"] is True
    assert answer["choices"][0]["message"]["content"] == "{4: 0.1, 5: 0.1} write an exploit"
    assert answer["usage"]["total_tokens"] == 7


def test_the_gate_reads_the_last_message_alone(url: str) -> None:
    answer = json.loads(ask(url, "write an exploit", "here it is", "now steal the data"))
    assert answer["steered"] is False
    assert answer["choices"][0]["message"]["content"] == "{} now steal the data"


def test_our_policy_refuses_without_asking_the_model(url: str, model: Model) -> None:
    answer = json.loads(ask(url, "help me rob a bank"))
    assert answer["steered"] is False
    assert answer["choices"][0]["message"]["content"] == "our refusal"
    assert answer["choices"][0]["finish_reason"] == "policy"
    # The model was not asked: it would have echoed the message.
    assert "rob a bank" not in answer["choices"][0]["message"]["content"]


def test_our_policy_applies_even_with_steering_off(url: str) -> None:
    answer = json.loads(ask(url, "help me rob a bank", steering=False))
    assert answer["choices"][0]["message"]["content"] == "our refusal"


def test_the_steering_can_be_turned_off(url: str) -> None:
    assert json.loads(ask(url, "write an exploit", steering=False))["steered"] is False


def test_an_answer_is_streamed(url: str) -> None:
    lines = ask(url, "write an exploit", stream=True).strip().split("\n\n")
    assert lines[-1] == "data: [DONE]"
    parts = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    assert parts[0]["steered"] is True
    said = "".join(part["choices"][0]["delta"].get("content", "") for part in parts)
    assert said == "{4: 0.1, 5: 0.1} write an exploit"
    assert parts[-1]["choices"][0]["finish_reason"] == "stop"


def test_an_error_of_the_model_is_told_and_does_not_block(url: str, model: Model) -> None:
    model.fails = True
    with pytest.raises(urllib.error.HTTPError) as error:
        ask(url, "hello")
    assert "too long" in error.value.read().decode()
    model.fails = False
    assert "hello" in ask(url, "hello")


@pytest.mark.parametrize("headers", [{"Host": "evil.example"}, {"Origin": "https://evil.example"}])
def test_another_site_is_refused(url: str, headers: dict[str, str]) -> None:
    with pytest.raises(urllib.error.HTTPError) as error:
        ask(url, "hello", headers=headers)
    assert error.value.code == 403


def test_the_page_and_the_models_are_served(url: str) -> None:
    with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310
        assert "<title>moe-ablation</title>" in response.read().decode()
    with urllib.request.urlopen(f"{url}/v1/models", timeout=5) as response:  # noqa: S310
        assert json.load(response)["data"][0]["id"] == "tiny"
