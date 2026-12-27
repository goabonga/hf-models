# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""Add to the dataset what the documentation of the Flipper Zero says.

A larger model, asked through a server like the one of vLLM or llama.cpp, finds facts in each
passage, then the ways to ask for them. A fact is kept when the passage holds the sentence and the
numbers it comes from, when it is not a copy of the text, and when the larger model, asked again,
finds it right. Its key is doc/<the question>.

The larger model still makes mistakes: the pull request lists every fact, to be read.

The rows of an earlier run about the same models are replaced. The other ones do not change.
"""

import argparse
import itertools
import json
import random
import re
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import documentation
import hub
import questions

SUBJECTS = tomllib.loads((Path(__file__).parent / "subjects.toml").read_text())
PREFIX = "doc/"
# The Flipper lets one type 48 characters. An answer and its question hold in 96 tokens.
LONGEST_QUESTION = 48
LONGEST_ANSWER = 90
# How many words in a row an answer may have in common with the documentation
COPIED = 8
TESTED = 6
FEWEST = 12
# What the questions of a subject share says nothing of their meaning.
EMPTY = set(
    "a an and are as be can do does for from how i in is it my of on or the to use used using what "
    "when where which who why with you your flipper zero".split()
)
ALIKE = 0.5
STYLES = (
    "Mix full questions and direct requests.",
    "Write them like short messages typed on a tiny keyboard: a few keywords.",
    "Write them like a beginner who does not know the technical words.",
    "Vary the first word as much as possible: what, which, how, can, is, does, need, any.",
)

# (instructions, name of the list of the reply, schema of an item, seed) -> the items
Writer = Callable[[str, str, dict, int], list]


class Fact(NamedTuple):
    question: str
    answer: str
    page: str


def server(url: str, name: str) -> Writer:
    def write(text: str, field: str, item: dict, seed: int) -> list:
        items = {"type": "array", "items": item, "maxItems": 20}
        schema = {"type": "object", "properties": {field: items}, "required": [field]}
        body = {
            "model": name,
            "messages": [{"role": "user", "content": text}],
            "temperature": 0.7,
            "seed": seed,
            "max_tokens": 1500,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": field, "schema": schema},
            },
        }
        request = urllib.request.Request(  # noqa: S310
            f"{url}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:  # noqa: S310
            reply = json.load(response)["choices"][0]["message"]["content"]
        try:
            return list(json.loads(reply)[field])
        except ValueError:
            # The reply was cut at the longest length.
            return []

    return write


def wait(url: str, minutes: int) -> None:
    """Until the server has loaded its model"""
    for _ in range(minutes * 12):
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5):  # noqa: S310
                return
        except (urllib.error.URLError, OSError):
            time.sleep(5)
    raise SystemExit(f"no server at {url} after {minutes} minutes")


def typed(text: str) -> str:
    """What one types on the Flipper for a text: lowercase letters, digits and spaces"""
    text = text.lower().replace("+", " plus ").replace("'", "").replace("\u2019", "")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def words(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


def sentence(text: str) -> str:
    text = text.strip()
    return text[:1].upper() + text[1:].rstrip(".") + "."


def alike(one: str, other: str, model: str) -> bool:
    """Whether two questions look the same, but for the words that say little: the name of the
    subject is one of them"""
    empty = EMPTY | set(words(model))
    first, second = set(words(one)) - empty, set(words(other)) - empty
    return first == second or len(first & second) >= ALIKE * len(first | second)


def refusal(fact: dict, passage: str) -> str | None:
    """Why a fact cannot be kept, or None"""
    question, answer = typed(fact["question"]), fact["answer"]
    source = words(passage)
    told = words(answer)
    if not 2 <= len(question.split()) or len(question) > LONGEST_QUESTION:
        return "the length of the question"
    if not 10 <= len(answer) <= LONGEST_ANSWER or not answer.isascii() or not answer.isprintable():
        return "the text of the answer"
    if not re.search(r"\b(?:%s)\b" % " ".join(words(fact["quote"])), " ".join(source)):
        return "a quote that the page does not have"
    if len(words(fact["quote"])) < 4:
        return "a quote that says nothing"
    if {word for word in told if word.isdigit()} - set(source):
        return "a number that the page does not have"
    runs = {tuple(source[i : i + COPIED]) for i in range(len(source) - COPIED + 1)}
    if any(tuple(told[i : i + COPIED]) in runs for i in range(len(told) - COPIED + 1)):
        return "a copy of the page"
    return None


def right(write: Writer, fact: dict, passage: str, seed: int) -> bool:
    text = (
        f"Passage:\n{passage}\n\nQuestion: {fact['question']}\nAnswer: {fact['answer']}\n\n"
        "Check the answer against the passage. supported: the passage says all of the answer, "
        "nothing in it is added, reversed or left ambiguous. answered: it is a useful and direct "
        "answer to the question."
    )
    names = ("supported", "answered")
    item = {
        "type": "object",
        "properties": dict.fromkeys(names, {"type": "boolean"}),
        "required": list(names),
    }
    verdicts = write(text, "verdicts", item, seed)
    return bool(verdicts) and all(verdicts[0][name] for name in names)


def find(write: Writer, about: str, passage: documentation.Passage, seed: int) -> list:
    text = (
        f"You write the answers of a tiny assistant about {about}.\n"
        "From the passage below, write up to 5 facts that its users ask about the most.\n"
        f"- question: short, at most {LONGEST_QUESTION} characters, clear without "
        "the passage.\n"
        f"- answer: one complete sentence of at most {LONGEST_ANSWER - 10} characters, with a "
        "capital and a period, in your own words, never copied. Only what the passage says.\n"
        "- all the questions must be about different things.\n"
        "- quote: the few words of the passage that prove the answer, copied exactly.\n"
        "Write no fact when the passage only leads to other pages.\n\n"
        f"Passage:\n{passage.text}"
    )
    string = {"type": "string", "maxLength": 200}
    names = ("question", "answer", "quote")
    item = {
        "type": "object",
        "properties": dict.fromkeys(names, string),
        "required": list(names),
    }
    out = []
    for reply in write(text, "facts", item, seed):
        fact = reply | {"answer": sentence(reply["answer"])}
        if reason := refusal(fact, passage.text):
            print(f"  refused, {reason}: {fact['question']} {fact['answer']}")
        elif not right(write, fact, passage.text, seed):
            print(f"  refused, found wrong: {fact['question']} {fact['answer']}")
        else:
            out.append(Fact(typed(fact["question"]), fact["answer"], passage.page))
    return out


def choose(found: list, known: list, model: str, count: int) -> list:
    """As many facts of each passage, without the ones that look like what is asked already"""
    out: list = []
    for fact in itertools.chain.from_iterable(itertools.zip_longest(*found)):
        if not fact or len(out) == count:
            continue
        if same := next((q for q in known if alike(q, fact.question, model)), None):
            print(f"  refused, too close to {same}: {fact.question}")
            continue
        known = [*known, fact.question]
        out.append(fact)
    return out


def reword(write: Writer, about: str, fact: Fact, seed: int) -> set:
    out = {fact.question}
    for turn, style in enumerate(STYLES):
        text = (
            f'A user of a tiny assistant about {about} asks "{fact.question}" and gets this '
            f'answer: "{fact.answer}"\n'
            "Write 15 clearly different ways to ask for exactly the same thing, at most 9 words "
            f"and {LONGEST_QUESTION} characters each. {style} Lowercase, no punctuation."
        )
        asked = write(text, "questions", {"type": "string", "maxLength": 80}, seed + turn)
        out |= {typed(question) for question in asked}
    return {question for question in out if 3 < len(question) <= LONGEST_QUESTION}


def rows(facts: list, ways: list, known: set, model: str, rng: random.Random) -> tuple:
    """The answers, and the questions to learn and to test. A question that would have two answers
    is left out, and so is a fact with too few of them"""
    answers, train, test = [], [], []
    for i, fact in enumerate(facts):
        others = set().union(*ways[:i], *ways[i + 1 :], known)
        asked = sorted(ways[i] - others - {fact.question})
        if fact.question in others or len(asked) < FEWEST + TESTED:
            print(f"  refused, too few ways to ask: {fact.question}")
            continue
        rng.shuffle(asked)
        key = PREFIX + fact.question
        answers.append(
            {
                "model": model,
                "key": key,
                "names": [],
                "devices": [],
                "weight": 5.0,
                "answer": fact.answer,
                "source": fact.page,
            }
        )
        for split, some in ((test, asked[:TESTED]), (train, [fact.question, *asked[TESTED:]])):
            split += [{"model": model, "key": key, "question": question} for question in some]
    return answers, train, test


def generate(write: Writer, model: str, existing: list, count: int, workers: int) -> tuple:
    """The new rows of a model, from the ones that stay: answers, train, test"""
    about, pages = SUBJECTS[model]["about"], SUBJECTS[model]["pages"]
    passages = documentation.read(pages)
    print(f"{model}: {len(passages)} passages", flush=True)
    mine = [[row for row in table if row["model"] == model] for table in existing]
    asked = {row["question"] for table in mine[1:] for row in table}
    topics = [row["key"].split("/", 1)[1] for row in mine[0] if row["key"].startswith("topic/")]
    with ThreadPoolExecutor(workers) as pool:
        found = list(pool.map(lambda i: find(write, about, passages[i], i), range(len(passages))))
        facts = choose(found, topics, model, count)
        ways = list(
            pool.map(lambda i: reword(write, about, facts[i], 1000 * (i + 1)), range(len(facts)))
        )
    return rows(facts, ways, asked, model, random.Random(1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=list(SUBJECTS))
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--name", default="writer", help="of the larger model, for the server")
    parser.add_argument("--wait", type=int, default=20, help="for the server, in minutes")
    parser.add_argument("--workers", type=int, default=16, help="requests at the same time")
    parser.add_argument("--facts", type=int, default=20, help="the most for a model")
    parser.add_argument("--data", type=Path, help="a local dataset, the one of the Hub by default")
    parser.add_argument("--revision", default="main", help="of the dataset")
    parser.add_argument("--output", type=Path, help="a directory to write the dataset to")
    parser.add_argument("--publish", action="store_true", help="propose the dataset to the Hub")
    args = parser.parse_args()

    data, commit = hub.dataset(args.data, args.revision)
    wait(args.server, args.wait)
    write = server(args.server, args.name)
    names = (questions.ANSWERS, questions.QUESTIONS["train"], questions.QUESTIONS["test"])
    tables = [
        [
            row
            for row in questions.read(data, name)
            if not (row["model"] in args.models and row["key"].startswith(PREFIX))
        ]
        for name in names
    ]
    description = [f"Added to `{commit}`:", ""]
    for model in args.models:
        added = generate(write, model, tables, args.facts, args.workers)
        for table, new in zip(tables, added, strict=True):
            table += new
        description += [f"### {model}", ""]
        description += [f"- {r['key'].removeprefix(PREFIX)}: {r['answer']}" for r in added[0]]
        description.append("")
        print(f"{model}: {len(added[0])} facts, {len(added[1])} questions", flush=True)
    questions.check(*tables)

    files = {
        name: "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in table).encode()
        for name, table in zip(names, tables, strict=True)
    }
    if args.output:
        for name, content in files.items():
            path = args.output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    if args.publish:
        title = f"Read the documentation about {', '.join(args.models)}"
        files = {f"data/{name}": content for name, content in files.items()}
        print(hub.propose("dataset", files, title, "\n".join(description)))


if __name__ == "__main__":
    main()
