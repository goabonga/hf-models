# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Convert a llama2.c checkpoint and its tokenizer to a .tlm file, and read it back.

All the values are little endian. The file is made of:
- the header, HEADER: magic, dim, hidden_dim, layers, heads, kv_heads,
  vocab_size, max_context, size of the vocabulary, offset of the weights
- the vocabulary, for each token: score (f32), length (u8), bytes
- padding to 4 bytes, then the gains of the RMS norms (f32): attention and
  feed-forward of each layer, and the last one
- padding to WEIGHTS_ALIGN, then the matrices in the order the inference uses
  them: wq wk wv wo w1 w3 w2 for each layer, and the token embeddings

A matrix is a list of rows, each of them a scale (f32) and one int8 per column.
Every group of 4 columns is stored in the order 0 2 1 3: the Cortex-M4 SXTB16
instruction then unpacks columns 0 1 and 2 3 as pairs.
"""

import struct
from array import array

import torch
from llama import Llama, Tokenizer

MAGIC = b"TLM1"
HEADER = struct.Struct("<4s9I")
CHECKPOINT_HEADER = struct.Struct("<7i")
# Size of the sectors of the SD card
WEIGHTS_ALIGN = 512
# More columns could overflow the 32-bit sums of int8 * int16 products
MAX_COLUMNS = 512


def pad(data: bytearray, align: int) -> None:
    data.extend(bytes(-len(data) % align))


def pack_row(row) -> bytes:
    peak = max(abs(value) for value in row)
    scale = peak / 127 if peak else 1.0
    q = [max(-127, min(127, round(value / scale))) for value in row]
    for i in range(0, len(q), 4):
        q[i + 1], q[i + 2] = q[i + 2], q[i + 1]
    return struct.pack(f"<f{len(q)}b", scale, *q)


def pack_vocabulary(tokenizer: bytes, vocab_size: int) -> bytes:
    data = bytearray()
    offset = 4  # skip the length of the longest token
    for _ in range(vocab_size):
        score, length = struct.unpack_from("<fi", tokenizer, offset)
        offset += 8
        if not 0 <= length <= 255 or offset + length > len(tokenizer):
            raise ValueError("the tokenizer does not match the checkpoint")
        data += struct.pack("<fB", score, length)
        data += tokenizer[offset : offset + length]
        offset += length
    return bytes(data)


def convert(checkpoint: bytes, tokenizer: bytes) -> bytes:
    config = CHECKPOINT_HEADER.unpack_from(checkpoint)
    dim, hidden, layers, heads, kv_heads, vocab_size, context = config
    if vocab_size < 0:
        raise ValueError("a separate output matrix is not supported")
    if min(config) <= 0 or dim % heads or heads % kv_heads:
        raise ValueError("not a llama2.c checkpoint")
    kv_dim = dim // heads * kv_heads
    if dim % 4 or hidden % 4 or (dim // heads) % 2:
        raise ValueError("the sizes of the matrices have to be multiples of 4")
    if max(dim, hidden) > MAX_COLUMNS:
        raise ValueError(f"more than {MAX_COLUMNS} columns are not supported")

    values = memoryview(checkpoint)[CHECKPOINT_HEADER.size :]
    position = 0

    def take(count: int) -> array:
        nonlocal position
        part = array("f", bytes(values[position * 4 : (position + count) * 4]))
        if len(part) != count:
            raise ValueError("the checkpoint is truncated")
        position += count
        return part

    # In the order of the checkpoint. Matrices are (rows, columns)
    embeddings = take(vocab_size * dim)
    norm_attention = take(layers * dim)
    matrices = {}
    for name, rows, columns in (
        ("wq", dim, dim),
        ("wk", kv_dim, dim),
        ("wv", kv_dim, dim),
        ("wo", dim, dim),
    ):
        matrices[name] = (columns, [take(rows * columns) for _ in range(layers)])
    norm_feed_forward = take(layers * dim)
    for name, rows, columns in (
        ("w1", hidden, dim),
        ("w2", dim, hidden),
        ("w3", hidden, dim),
    ):
        matrices[name] = (columns, [take(rows * columns) for _ in range(layers)])
    norm_last = take(dim)

    vocabulary = pack_vocabulary(tokenizer, vocab_size)
    data = bytearray(HEADER.size)
    data += vocabulary
    pad(data, 4)
    for layer in range(layers):
        for norm in (norm_attention, norm_feed_forward):
            data += norm[layer * dim : (layer + 1) * dim].tobytes()
    data += norm_last.tobytes()
    pad(data, WEIGHTS_ALIGN)
    HEADER.pack_into(data, 0, MAGIC, *config, len(vocabulary), len(data))

    def add_matrix(matrix: array, columns: int) -> None:
        for start in range(0, len(matrix), columns):
            data.extend(pack_row(matrix[start : start + columns]))

    for layer in range(layers):
        for name in ("wq", "wk", "wv", "wo", "w1", "w3", "w2"):
            columns, per_layer = matrices[name]
            add_matrix(per_layer[layer], columns)
    add_matrix(embeddings, dim)
    return bytes(data)


def read(data: bytes) -> tuple[Llama, Tokenizer]:
    """The model as the Flipper runs it, with its rounded weights"""
    magic, *config, _, position = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ValueError("not a .tlm file")
    dim, hidden, layers, heads, kv_heads, vocab_size, _ = config

    pieces, scores = [], []
    offset = HEADER.size
    for _ in range(vocab_size):
        score, length = struct.unpack_from("<fB", data, offset)
        offset += 5
        pieces.append(data[offset : offset + length].decode())
        scores.append(score)
        offset += length
    tokenizer = Tokenizer.of(pieces, scores)

    offset += -offset % 4
    count = (2 * layers + 1) * dim
    gains = torch.tensor(struct.unpack_from(f"<{count}f", data, offset)).view(-1, dim)

    def matrix(rows: int, columns: int) -> torch.Tensor:
        nonlocal position
        size = 4 + columns
        out = []
        for start in range(position, position + rows * size, size):
            scale, *row = struct.unpack_from(f"<f{columns}b", data, start)
            out.append(torch.tensor(row).view(-1, 4)[:, [0, 2, 1, 3]].flatten() * scale)
        position += rows * size
        return torch.stack(out)

    model = Llama(dim, hidden, layers, heads, kv_heads, vocab_size)
    kv_dim = dim // heads * kv_heads
    with torch.no_grad():
        model.norm_attention.copy_(gains[:-1:2])
        model.norm_feed_forward.copy_(gains[1::2])
        model.norm_last.copy_(gains[-1])
        for layer in range(layers):
            for weights, rows, columns in (
                (model.wq, dim, dim),
                (model.wk, kv_dim, dim),
                (model.wv, kv_dim, dim),
                (model.wo, dim, dim),
                (model.w1, hidden, dim),
                (model.w3, hidden, dim),
                (model.w2, dim, hidden),
            ):
                weights[layer].copy_(matrix(rows, columns))
        model.embeddings.copy_(matrix(vocab_size, dim))
    if position != len(data):
        raise ValueError("the file is not complete")
    return model, tokenizer
