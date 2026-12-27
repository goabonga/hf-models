# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Train a model on the questions of the dataset, and score it.

A text is a question, a new line and its answer.
"""

import argparse
import collections
import itertools
import json
import math
import os
import random
import time
from pathlib import Path

import evaluate
import hub
import questions
import tlm
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from llama import BEGIN, CONTEXT, END, Llama, Tokenizer, ask


class Sampler:
    def __init__(self, tokenizer: Tokenizer, facts: list, seed: int):
        self.rng = random.Random(seed)
        self.tokenizer = tokenizer
        self.answers = [tokenizer.encode(fact.answer) + [END] for fact in facts]
        self.names = [fact.names for fact in facts]
        self.questions = [fact.questions for fact in facts]
        self.weights = list(itertools.accumulate(fact.weight for fact in facts))
        self.devices = [fact.devices for fact in facts]
        self.cache = {}

    def encode(self, question: str) -> list:
        if question not in self.cache:
            if len(self.cache) > 500_000:
                self.cache.clear()
            self.cache[question] = self.tokenizer.encode(question + "\n")
        return self.cache[question]

    def batch(self, size: int):
        rows = []
        facts = range(len(self.answers))
        for i in self.rng.choices(facts, cum_weights=self.weights, k=size):
            question = self.rng.choice(self.questions[i])
            name = self.rng.choice(self.names[i])
            name = questions.dress(self.rng, question, name, self.devices[i])
            question = question.format(name)
            question = questions.vary(self.rng, question)
            rows.append(([BEGIN] + self.encode(question), self.answers[i]))
        length = min(max(len(q) + len(a) for q, a in rows), CONTEXT + 1)
        tokens = torch.zeros(size, length, dtype=torch.long)
        targets = torch.full((size, length), -100)
        for row, (question, answer) in enumerate(rows):
            line = (question + answer)[:length]
            tokens[row, : len(line)] = torch.tensor(line)
            # Only the answers are learnt
            start = len(question)
            targets[row, start : len(line)] = tokens[row, start : len(line)]
        return tokens[:, :-1], targets[:, 1:]


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="the name of a model of the dataset")
    parser.add_argument("--output", type=Path, help="a directory to write the files to")
    parser.add_argument("--publish", action="store_true", help="propose the files to the Hub")
    parser.add_argument("--data", type=Path, help="a local dataset, the one of the Hub by default")
    parser.add_argument("--revision", default="main", help="of the dataset")
    for name, value in (
        ("dim", 48),
        ("hidden", 96),
        ("layers", 3),
        ("heads", 4),
        ("kv-heads", 2),
        ("vocab", 320),
        ("batch", 256),
        ("steps", 7000),
        ("threads", 4),
    ):
        parser.add_argument(f"--{name}", type=int, default=value)
    parser.add_argument("--rate", type=float, default=4e-3)
    return parser


def train(args: argparse.Namespace, data: Path) -> bytes:
    """The content of the .tlm file"""
    torch.manual_seed(1)

    facts = questions.facts(data, args.model)
    texts = collections.Counter()
    rng = random.Random(3)
    for _, answer, names, asked, weight, _ in facts:
        texts[answer] += weight
        for _ in range(20):
            question = rng.choice(asked).format(rng.choice(names))
            texts[question] += weight / 20
    tokenizer = Tokenizer(texts, args.vocab)

    shape = (args.dim, args.hidden, args.layers, args.heads, args.kv_heads)
    model = Llama(*shape, args.vocab)
    print(f"{sum(p.numel() for p in model.parameters())} parameters", flush=True)
    decay = [p for p in model.parameters() if p.dim() == 2 and p.shape[0] > args.layers]
    other = [p for p in model.parameters() if not any(p is d for d in decay)]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.02}, {"params": other, "weight_decay": 0}],
        lr=args.rate,
        betas=(0.9, 0.98),
    )
    sampler = Sampler(tokenizer, facts, 1)
    check = questions.exam(data, args.model, random.Random(2), 25)

    start = time.time()
    for step in range(args.steps):
        progress = step / args.steps
        rate = args.rate * min(1, (step + 1) / 200)
        rate *= 0.02 + 0.98 * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = rate
        tokens, targets = sampler.batch(args.batch)
        learnt = targets >= 0
        loss = F.cross_entropy(model(tokens, learnt), targets[learnt])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 1000 == 999:
            answers = ask(model, tokenizer, [q for _, q, _ in check])
            right = sum(a == b for a, (_, _, b) in zip(answers, check, strict=True))
            print(
                f"step {step + 1} at {time.time() - start:.0f} s, loss {loss.item():.4f}, "
                f"exam {right / len(check):.1%}",
                flush=True,
            )
    return tlm.convert(model.dump(), tokenizer.dump())


def published(model: str) -> bytes | None:
    try:
        return Path(hf_hub_download(hub.REPOSITORY, f"{model}.tlm")).read_bytes()
    except EntryNotFoundError:
        return None


def describe(after: dict, before: dict | None, commit: str) -> str:
    """The scores of the new file, next to the ones of the published one"""
    lines = [
        f"Learnt from https://huggingface.co/datasets/{hub.REPOSITORY} at `{commit}`.",
        "",
        "| Questions | New | Published |",
        "| --- | --- | --- |",
    ]
    for kind, value in after.items():
        old = f"{before[kind]:.1%}" if before else "none"
        lines.append(f"| {kind} | {value:.1%} | {old} |")
    return "\n".join(lines)


def main() -> None:
    args = arguments().parse_args()
    torch.set_num_threads(args.threads)
    data, commit = hub.dataset(args.data, args.revision)
    content = train(args, data)

    exam = evaluate.exam(data, args.model)
    scores = evaluate.score(content, exam, 25)
    print(json.dumps(scores, indent=2), flush=True)
    report = {"dataset": commit, "code": os.environ.get("CODE_COMMIT"), "scores": scores}
    files = {
        f"{args.model}.tlm": content,
        f"scores/{args.model}.json": (json.dumps(report, indent=2) + "\n").encode(),
    }
    if args.output:
        for name, value in files.items():
            path = args.output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
    if args.publish:
        old = published(args.model)
        before = evaluate.score(old, exam) if old else None
        title = f"Train {args.model}: {scores['all']:.1%}"
        print(hub.propose("model", files, title, describe(scores, before, commit)))


if __name__ == "__main__":
    main()
