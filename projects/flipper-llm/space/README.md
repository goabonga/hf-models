---
title: Flipper LLM
emoji: 🐬
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.13"
app_file: app.py
license: mit
short_description: Tiny language models of a Flipper Zero, on its screen
models:
  - goabonga/flipper-llm
datasets:
  - goabonga/flipper-llm
---

# Flipper LLM

The app that asks the [language models](https://huggingface.co/goabonga/flipper-llm) of a Flipper
Zero, with the screen that it has there: choose a model, write a question of up to 47 characters
about its subject, then save.

The models are the same files, and their answers are the ones of the likeliest words. They run on
the server of this Space, not in the page.

Not affiliated with Flipper Devices. The code is made in
[hf-models](https://github.com/goabonga/hf-models/tree/main/projects/flipper-llm/space). The fonts
have [their own licenses](fonts/README.md).
