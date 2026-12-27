# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""The tokenizer and the model, small enough for a Flipper Zero.

Both are written like llama2.c does, for tlm.py to convert.
"""

import collections
import itertools
import math
import re
import struct

import torch
import torch.nn.functional as F

BEGIN, END = 1, 2
CONTEXT = 96


class Tokenizer:
    """Byte pairs merged like tiny_llama_encode does. Digits stay separate, for
    the model to see the numbers"""

    def __init__(self, texts: collections.Counter, size: int):
        words = collections.Counter()
        for text, count in texts.items():
            for word in re.findall(r" ?[^\s\d]+|\d|\s", text):
                words[word] += count
        characters = sorted(set("".join(words)))
        self.pieces = ["<unk>", "<s>", "</s>"] + characters
        self.scores = [0.0] * len(self.pieces)
        self.ids = {piece: i for i, piece in enumerate(self.pieces) if i > END}
        splits = {word: list(word) for word in words}
        while len(self.pieces) < size:
            pairs = collections.Counter()
            for word, parts in splits.items():
                for pair in itertools.pairwise(parts):
                    pairs[pair] += words[word]
            (left, right), _ = max(pairs.items(), key=lambda p: (p[1], p[0]))
            self.ids.setdefault(left + right, len(self.pieces))
            self.pieces.append(left + right)
            self.scores.append(-float(len(self.pieces)))
            for word, parts in splits.items():
                splits[word] = self.merge(parts, left + right)

    @classmethod
    def of(cls, pieces: list, scores: list) -> "Tokenizer":
        """One that is trained already"""
        tokenizer = cls.__new__(cls)
        tokenizer.pieces, tokenizer.scores = pieces, scores
        tokenizer.ids = {piece: i for i, piece in enumerate(pieces) if i > END}
        return tokenizer

    @staticmethod
    def merge(parts: list, piece: str) -> list:
        out = []
        for part in parts:
            if out and len(out[-1]) + len(part) == len(piece):
                if out[-1] + part == piece:
                    out[-1] = piece
                    continue
            out.append(part)
        return out

    def encode(self, text: str) -> list:
        parts = [c for c in text if c in self.ids]
        while True:
            best = max(
                (a + b for a, b in itertools.pairwise(parts) if a + b in self.ids),
                key=lambda piece: self.scores[self.ids[piece]],
                default=None,
            )
            if best is None:
                return [self.ids[part] for part in parts]
            parts = self.merge(parts, best)

    def decode(self, tokens: list) -> str:
        return "".join(self.pieces[t] for t in tokens if t > END)

    def dump(self) -> bytes:
        out = struct.pack("<i", max(map(len, self.pieces)))
        for piece, score in zip(self.pieces, self.scores, strict=True):
            data = piece.encode()
            out += struct.pack("<fi", score, len(data)) + data
        return out


class Llama(torch.nn.Module):
    def __init__(self, dim, hidden, layers, heads, kv_heads, vocab):
        super().__init__()
        self.config = (dim, hidden, layers, heads, kv_heads, vocab, CONTEXT)
        self.heads, self.kv_heads, self.head = heads, kv_heads, dim // heads
        kv = self.head * kv_heads

        def matrices(rows, columns, scale=1.0):
            return torch.nn.ParameterList(
                torch.randn(rows, columns) * 0.02 * scale for _ in range(layers)
            )

        last = 1 / math.sqrt(2 * layers)
        self.embeddings = torch.nn.Parameter(torch.randn(vocab, dim) * 0.02)
        self.norm_attention = torch.nn.Parameter(torch.ones(layers, dim))
        self.wq, self.wo = matrices(dim, dim), matrices(dim, dim, last)
        self.wk, self.wv = matrices(kv, dim), matrices(kv, dim)
        self.norm_feed_forward = torch.nn.Parameter(torch.ones(layers, dim))
        self.w1, self.w3 = matrices(hidden, dim), matrices(hidden, dim)
        self.w2 = matrices(dim, hidden, last)
        self.norm_last = torch.nn.Parameter(torch.ones(dim))
        angles = torch.arange(CONTEXT)[:, None] / 10000 ** (
            torch.arange(0, self.head, 2) / self.head
        )
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())

    def rotate(self, x):
        a, b = x[..., 0::2], x[..., 1::2]
        cos, sin = self.cos[: x.shape[2]], self.sin[: x.shape[2]]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)

    @staticmethod
    def norm(x, gains):
        return gains * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)

    def forward(self, tokens, where=None):
        batch, length = tokens.shape
        x = self.embeddings[tokens]
        for layer in range(self.config[2]):
            y = self.norm(x, self.norm_attention[layer])
            q, k, v = (
                F.linear(y, w[layer]).view(batch, length, -1, self.head).transpose(1, 2)
                for w in (self.wq, self.wk, self.wv)
            )
            repeat = self.heads // self.kv_heads
            k = self.rotate(k).repeat_interleave(repeat, 1)
            v = v.repeat_interleave(repeat, 1)
            y = F.scaled_dot_product_attention(self.rotate(q), k, v, is_causal=True)
            x = x + F.linear(y.transpose(1, 2).flatten(2), self.wo[layer])
            y = self.norm(x, self.norm_feed_forward[layer])
            y = F.silu(F.linear(y, self.w1[layer])) * F.linear(y, self.w3[layer])
            x = x + F.linear(y, self.w2[layer])
        if where is not None:
            x = x[where]
        return F.linear(self.norm(x, self.norm_last), self.embeddings)

    def parts(self) -> list:
        """The weights, in the order of a checkpoint"""
        parts = [self.embeddings, self.norm_attention, *self.wq, *self.wk, *self.wv]
        parts += [*self.wo, self.norm_feed_forward, *self.w1, *self.w2, *self.w3]
        return [*parts, self.norm_last]

    def dump(self) -> bytes:
        weights = [part.detach().numpy().astype("<f4").tobytes() for part in self.parts()]
        return struct.pack("<7i", *self.config) + b"".join(weights)


@torch.no_grad()
def ask(model: Llama, tokenizer: Tokenizer, questions: list) -> list:
    """Likeliest answers. Questions of the same length are run together"""
    groups = collections.defaultdict(list)
    for i, question in enumerate(questions):
        tokens = [BEGIN] + tokenizer.encode(question + "\n")
        groups[len(tokens)].append((i, tokens))
    answers = [""] * len(questions)
    for length, group in groups.items():
        tokens = torch.tensor([t for _, t in group])
        done = torch.zeros(len(group), dtype=torch.bool)
        while tokens.shape[1] < CONTEXT and not done.all():
            last = torch.zeros_like(tokens, dtype=torch.bool)
            last[:, -1] = True
            following = model(tokens, last).argmax(-1)
            following[done] = END
            done |= following == END
            tokens = torch.cat((tokens, following[:, None]), 1)
        for (i, _), row in zip(group, tokens.tolist(), strict=True):
            answers[i] = tokenizer.decode(row[length:])
    return answers
