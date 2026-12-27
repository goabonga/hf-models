# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Runs a .tlm file like the Flipper Zero does, with the likeliest token each time.

The format is described in tlm.py, next to the code of the training:
https://github.com/goabonga/hf-models/tree/main/projects/flipper-llm/jobs
"""

import itertools
import struct

import numpy as np

HEADER = struct.Struct("<4s9I")
BEGIN, END = 1, 2


class Model:
    def __init__(self, data: bytes) -> None:
        magic, *config, _, position = HEADER.unpack_from(data)
        if magic != b"TLM1":
            raise ValueError("not a .tlm file")
        dim, hidden, layers, heads, kv_heads, vocabulary, self.context = config
        self.head = dim // heads
        self.repeat = heads // kv_heads

        self.pieces, self.scores = [], []
        offset = HEADER.size
        for _ in range(vocabulary):
            score, length = struct.unpack_from("<fB", data, offset)
            offset += 5
            self.pieces.append(data[offset : offset + length].decode())
            self.scores.append(score)
            offset += length
        self.ids = {piece: i for i, piece in enumerate(self.pieces) if i > END}

        offset += -offset % 4
        gains = np.frombuffer(data, "<f4", (2 * layers + 1) * dim, offset).reshape(-1, dim)
        self.gains, self.last = gains[:-1].reshape(layers, 2, dim), gains[-1]

        def matrix(rows: int, columns: int) -> np.ndarray:
            nonlocal position
            row = np.dtype([("scale", "<f4"), ("values", "i1", (columns // 4, 4))])
            read = np.frombuffer(data, row, rows, position)
            position += row.itemsize * rows
            # The Flipper reads the columns two by two.
            values = read["values"][:, :, [0, 2, 1, 3]].reshape(rows, columns)
            return values * read["scale"][:, None]

        kv = self.head * kv_heads
        shapes = [(dim, dim), (kv, dim), (kv, dim), (dim, dim)]
        shapes += [(hidden, dim), (hidden, dim), (dim, hidden)]
        self.layers = [[matrix(*shape) for shape in shapes] for _ in range(layers)]
        self.embeddings = matrix(vocabulary, dim)

        powers = 10000 ** (np.arange(0, self.head, 2) / self.head)
        angles = np.arange(self.context)[:, None] / powers
        self.cos, self.sin = np.cos(angles), np.sin(angles)

    def encode(self, text: str) -> list[int]:
        parts = [character for character in text if character in self.ids]
        while pairs := [
            (self.scores[self.ids[a + b]], a + b)
            for a, b in itertools.pairwise(parts)
            if a + b in self.ids
        ]:
            best = max(pairs)[1]
            merged: list[str] = []
            for part in parts:
                if merged and merged[-1] + part == best:
                    merged[-1] = best
                else:
                    merged.append(part)
            parts = merged
        return [self.ids[part] for part in parts]

    def next(self, tokens: list[int]) -> int:
        length = len(tokens)
        hidden = np.triu(np.full((length, length), -np.inf), 1)
        x = self.embeddings[tokens]
        for (before, after), (wq, wk, wv, wo, w1, w3, w2) in zip(
            self.gains, self.layers, strict=True
        ):
            y = norm(x, before)
            q, k = self.rotate(self.split(y @ wq.T)), self.rotate(self.split(y @ wk.T))
            k, v = (part.repeat(self.repeat, 0) for part in (k, self.split(y @ wv.T)))
            weights = q @ k.transpose(0, 2, 1) / self.head**0.5 + hidden
            weights = np.exp(weights - weights.max(-1, keepdims=True))
            weights /= weights.sum(-1, keepdims=True)
            x = x + (weights @ v).transpose(1, 0, 2).reshape(length, -1) @ wo.T
            y = norm(x, after)
            gate = y @ w1.T
            x = x + (gate / (1 + np.exp(-gate)) * (y @ w3.T)) @ w2.T
        return int((self.embeddings @ norm(x[-1], self.last)).argmax())

    def split(self, x: np.ndarray) -> np.ndarray:
        """By head, then by token"""
        return x.reshape(len(x), -1, self.head).transpose(1, 0, 2)

    def rotate(self, x: np.ndarray) -> np.ndarray:
        cos, sin = self.cos[: x.shape[1]], self.sin[: x.shape[1]]
        a, b = x[..., 0::2], x[..., 1::2]
        return np.stack((a * cos - b * sin, a * sin + b * cos), -1).reshape(x.shape)

    def answer(self, question: str) -> list[str]:
        """The pieces of the answer, as the Flipper shows them one after the other"""
        tokens = [BEGIN, *self.encode(question + "\n")]
        pieces = []
        while len(tokens) < self.context:
            token = self.next(tokens)
            if token in (BEGIN, END):
                break
            tokens.append(token)
            pieces.append(self.pieces[token])
        return pieces


def norm(x: np.ndarray, gains: np.ndarray) -> np.ndarray:
    return gains * x / np.sqrt(np.square(x).mean(-1, keepdims=True) + 1e-5)
