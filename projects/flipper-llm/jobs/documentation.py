# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""The user documentation of the Flipper Zero, cut in passages.

docs.flipper.net gives each page in markdown, and lists them in llms.txt. The text belongs to
Flipper Devices: it is read to find facts, and never published.
"""

import html
import re
import time
import urllib.request
from typing import NamedTuple

SITE = "https://docs.flipper.net/"
INDEX = f"{SITE}zero/llms.txt"
LONGEST = 3000


class Passage(NamedTuple):
    page: str
    text: str


def fetch(url: str) -> str:
    if not url.startswith(SITE):
        raise ValueError(f"{url} is not a page of the documentation")
    request = urllib.request.Request(url, headers={"User-Agent": "flipper-llm"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        return str(response.read().decode())


def pages(index: str, wanted: list) -> list:
    """The pages of the index that are asked for: a path, or all that is under it with /*"""
    found = re.findall(rf"\(({re.escape(SITE)}zero/[^)\s]+)\.md\)", index)
    out = []
    for path in wanted:
        prefix = path.removesuffix("*")
        chosen = [
            url
            for url in found
            if (page := url.removeprefix(f"{SITE}zero/")) == path
            or (path.endswith("/*") and page.startswith(prefix))
        ]
        if not chosen:
            raise ValueError(f"the documentation has no page {path}")
        out += chosen
    return list(dict.fromkeys(out))


def clean(markdown: str) -> str:
    """The text of a page, without what only serves its layout"""
    text = re.sub(r"\A---\n.*?\n---\n", "", markdown, flags=re.DOTALL)
    # The warnings are in the attribute of a frame.
    text = re.sub(r':::Iframe\{(?:[^"}]|"[^"]*")*?code="([^"]*)"(?:[^"}]|"[^"]*")*\}', r"\1", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = html.unescape(html.unescape(text)).replace("\xa0", " ")
    text = re.sub(r"<(style|script).*?</\1>", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"^\s*:{3,}.*$|^\s*\*\*\*\s*$|^> Documentation index.*$", "", text, flags=re.M)
    # The pictures of the buttons, which their names follow.
    text = re.sub(r"%\w+%", "", text).replace("**", "")
    lines = [line.strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def passages(page: str, text: str) -> list:
    """The sections of a page, the long ones cut between two paragraphs"""
    out = []
    for section in re.split(r"\n(?=#+ )", text):
        part = ""
        for paragraph in section.split("\n\n"):
            if part and len(part) + len(paragraph) > LONGEST:
                out.append(Passage(page, part.strip()))
                part = ""
            part += paragraph + "\n\n"
        out.append(Passage(page, part.strip()))
    # A title, or a sentence that leads to another page, says nothing.
    return [passage for passage in out if len(passage.text) > 150]


def read(wanted: list) -> list:
    out = []
    for url in pages(fetch(INDEX), wanted):
        out += passages(url, clean(fetch(f"{url}.md")))
        time.sleep(0.5)
    return out
