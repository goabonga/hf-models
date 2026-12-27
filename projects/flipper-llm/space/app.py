# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

"""The app of the Flipper Zero that asks the models, in a page: screen.js draws what its screen
shows, and the models run here."""

import functools
import json
import os
from pathlib import Path

import gradio as gr
from huggingface_hub import HfApi, hf_hub_download
from model import Model

REPOSITORY = "goabonga/flipper-llm"
HERE = Path(__file__).parent
# What the app of the Flipper lets one type
LONGEST_QUESTION = 47


def models(_: object = None) -> list[str]:
    """The names of the models, from the Hub, or from the directory MODELS. The page always sends
    one argument to a function"""
    if local := os.environ.get("MODELS"):
        files = [path.name for path in Path(local).iterdir()]
    else:
        files = HfApi().list_repo_files(REPOSITORY)
    return sorted((f.removesuffix(".tlm") for f in files if f.endswith(".tlm")), key=str.lower)


@functools.lru_cache(maxsize=32)
def load(path: str) -> Model:
    return Model(Path(path).read_bytes())


def answer(asked: list[str]) -> list[str]:
    """The pieces of the answer to a model and a question"""
    name, question = asked
    if name not in models():
        raise gr.Error("There is no such model")
    if local := os.environ.get("MODELS"):
        path = str(Path(local) / f"{name}.tlm")
    else:
        # The path holds the commit: a new version is another path.
        path = hf_hub_download(REPOSITORY, f"{name}.tlm")
    return load(path).answer(" ".join(question[:LONGEST_QUESTION].lower().split()))


with gr.Blocks(title="Flipper LLM") as demo:
    gr.HTML(
        html_template=(HERE / "screen.html").read_text(),
        css_template=(HERE / "screen.css").read_text(),
        js_on_load=(HERE / "screen.js").read_text(),
        fonts={path.stem: json.loads(path.read_text()) for path in HERE.glob("fonts/*.json")},
        longest=LONGEST_QUESTION,
        server_functions=[models, answer],
        apply_default_css=False,
    )

if __name__ == "__main__":
    demo.launch(css="body, gradio-app { background: #18181a !important } footer { opacity: .5 }")
