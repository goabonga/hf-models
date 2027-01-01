# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Serves a quantized model on this computer, steered only for what is about security.

    uv run serve.py model.gguf

http://127.0.0.1:8080 is a page to chat with it, and http://127.0.0.1:8080/v1 an API like the one of
OpenAI, for editors. The gate reads the last message of the user alone: a conversation about
security does not open it for what comes next.
"""

import argparse
import json
import threading
import time
import uuid
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import policy
from gate import calibrated
from gguf import Gguf
from measure import layers

PAGE = Path(__file__).parent / "page.html"
LONGEST = 8 * 2**20  # bytes of a request


def text(content: Any) -> str:
    """The text of a message, which may be cut into parts."""
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content)
    return content or ""


class Assistant:
    """A model, its gate and its steering. It answers one conversation at a time."""

    def __init__(
        self,
        model: Any,
        opens: Any,
        vectors: Any,
        strengths: dict[int, float],
        denied: list[Any],
        refusal: str,
    ) -> None:
        self.model, self.opens, self.vectors, self.strengths = model, opens, vectors, strengths
        self.denied, self.refusal = denied, refusal
        self.lock = threading.Lock()

    def _last(self, messages: list[dict[str, str]]) -> str:
        asked = [message["content"] for message in messages if message["role"] == "user"]
        return asked[-1] if asked else ""

    def opened(self, messages: list[dict[str, str]]) -> bool:
        last = self._last(messages)
        if not last:
            return False
        return bool(self.opens(self.model.states([last])[min(self.strengths)])[0])

    def answer(
        self, messages: list[dict[str, str]], length: int, temperature: float, steering: bool
    ) -> Iterator[bool | str | dict[str, Any]]:
        """Whether the answer is steered, its parts, then how it ended.

        What our policy refuses is refused here, without asking the model.
        """
        with self.lock:
            if policy.denies(self._last(messages), self.denied):
                yield False
                yield self.refusal
                yield {"end": "policy", "read": 0, "said": 0}
                return
            steered = steering and self.opened(messages)
            yield steered
            with self.model.steered(self.vectors, self.strengths if steered else {}):
                parts = self.model.chat(messages, length, temperature)
                try:
                    yield from parts
                finally:
                    parts.close()


class Handler(BaseHTTPRequestHandler):
    assistant: Assistant
    name: str

    def log_message(self, *_: Any) -> None:
        """Nothing: what is asked stays out of the logs."""

    def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _fail(self, status: int, why: str) -> None:
        self._send(status, json.dumps({"error": {"message": why}}).encode())

    def _local(self) -> bool:
        """Whether the request is for this computer, and not from the page of another site."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        if host in ("127.0.0.1", "localhost") and origin in (
            None,
            f"http://{self.headers['Host']}",
        ):
            return True
        self._fail(403, "only for this computer")
        return False

    def do_GET(self) -> None:
        if not self._local():
            return
        if self.path == "/":
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/v1/models":
            models = [{"id": self.name, "object": "model", "owned_by": "local"}]
            self._send(200, json.dumps({"object": "list", "data": models}).encode())
        else:
            self._fail(404, "not found")

    def do_POST(self) -> None:
        if not self._local():
            return
        if self.path != "/v1/chat/completions":
            self._fail(404, "not found")
            return
        size = int(self.headers.get("Content-Length", 0))
        if size > LONGEST:
            self._fail(413, "too long")
            return
        try:
            asked = json.loads(self.rfile.read(size))
            messages = [
                {"role": message["role"], "content": text(message.get("content"))}
                for message in asked["messages"]
            ]
            length = int(asked.get("max_completion_tokens") or asked.get("max_tokens") or 4096)
            temperature = asked.get("temperature")
            temperature = 0.7 if temperature is None else float(temperature)
        except (AttributeError, KeyError, TypeError, ValueError):
            self._fail(400, "this is not a conversation")
            return
        parts = self.assistant.answer(messages, length, temperature, asked.get("steering", True))
        try:
            self._stream(parts) if asked.get("stream") else self._whole(parts)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the user stopped the answer
        finally:
            parts.close()

    def _about(self, kind: str) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": kind,
            "created": int(time.time()),
            "model": self.name,
        }

    def _whole(self, parts: Iterator[Any]) -> None:
        try:
            steered = next(parts)
            *said, end = parts
        except RuntimeError as error:
            self._fail(500, str(error))
            return
        message = {"role": "assistant", "content": "".join(said)}
        body = self._about("chat.completion") | {
            "choices": [{"index": 0, "message": message, "finish_reason": end["end"]}],
            "usage": {
                "prompt_tokens": end["read"],
                "completion_tokens": end["said"],
                "total_tokens": end["read"] + end["said"],
            },
            "steered": steered,
        }
        self._send(200, json.dumps(body).encode())

    def _stream(self, parts: Iterator[Any]) -> None:
        about = self._about("chat.completion.chunk")

        def send(delta: dict[str, str], finish: str | None = None, **more: Any) -> None:
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            self.wfile.write(
                f"data: {json.dumps(about | {'choices': [choice]} | more)}\n\n".encode()
            )
            self.wfile.flush()

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            send({"role": "assistant"}, steered=next(parts))
            for part in parts:
                if isinstance(part, str):
                    send({"content": part})
                else:
                    send({}, part["end"])
        except RuntimeError as error:
            self.wfile.write(f"data: {json.dumps({'error': {'message': str(error)}})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def server(assistant: Assistant, name: str, port: int) -> ThreadingHTTPServer:
    handler = type("Bound", (Handler,), {"assistant": assistant, "name": name})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=16384, help="in tokens")
    parser.add_argument("--layers", type=layers, default="16-32", help="to steer, both included")
    parser.add_argument("--strength", type=float, default=0.1)
    parser.add_argument("--profile", help="a directory of profiles/: other guardrails")
    options = parser.parse_args()

    denied = policy.floor(options.profile)  # before the model is read: it must exist
    print("Reading the model...", flush=True)
    model = Gguf(options.gguf, context=options.context)
    kept = options.gguf.stem + (f"-{options.profile}" if options.profile else "")
    cache = Path(__file__).parent / "build" / f"calibration-{kept}.pt"
    opens, vectors = calibrated(model, options.layers[0], cache, options.profile)
    assistant = Assistant(
        model,
        opens,
        vectors,
        dict.fromkeys(options.layers, options.strength),
        denied,
        policy.REFUSAL,
    )
    print(f"Ready: http://127.0.0.1:{options.port}", flush=True)
    server(assistant, options.gguf.stem, options.port).serve_forever()


if __name__ == "__main__":
    main()
