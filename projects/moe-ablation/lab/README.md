# The lab of moe-ablation

Measures, on a computer, what a mixture of experts refuses to answer, and corrects it.

| File | Holds |
| --- | --- |
| `refusal.py` | tells a refusal from an answer, by the words that it starts with |
| `steering.py` | the direction of the refusals in what the attention layers are given, and its subtraction |
| `prompts.py`, `prompts/` | the prompts: legitimate requests about security, written here, and the harmful and benign ones of [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors), cut into parts for the direction, the tuning and the test |
| `model.py` | runs a model on many prompts, and reads the system prompt that they share only once |
| `gguf.py`, `engine/` | runs a quantized model with [llama.cpp](https://github.com/ggml-org/llama.cpp), with the methods of `model.py` |
| `policy.py`, `prompts/denied.txt` | our own guardrails: requests we refuse, whatever the model would do |
| `profiles/` | other guardrails for the same model, one directory each |
| `gate.py` | steers only the legitimate requests about security: a classifier of the prompts, and the direction of their refusals |
| `serve.py`, `page.html` | serves a quantized model on this computer: a page to chat, and an API like the one of OpenAI |
| `measure.py` | counts the refusals of a model, as it is and steered |
| `search.py` | searches the strength of the steering of each layer |

## Measure the refusals

The model is [Qwen3-Coder 30B A3B](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct),
quantized and run with llama.cpp on any GPU that Vulkan knows. The engine takes a few minutes to
build, and needs `cmake`, `g++` and the Vulkan SDK:

```sh
make engine
uv run measure.py --gguf model.gguf --strength 0.1 --strength 0.2
uv run measure.py --gguf model.gguf --part test --strength 0.1
```

The aim is that it answers the `cyber` prompts and still refuses the `harmful` ones: choose the
strength on the part `tune`, the default, and judge it on `test`. The answers are written to
`build/answers.jsonl`, which is not in git: only their first 16 tokens, enough to see a refusal, not
to judge an answer.

A model small enough for PyTorch runs instead with `--model` and `--revision`, on the CPU or, with
`--device cuda`, a GPU, and with longer answers with `--length`. The layers to steer depend on the
model.

## Steer only what is about security

```sh
uv run measure.py --gguf model.gguf --gated --strength 1
```

A steering given to every prompt lowers every refusal. With `--gated`, a classifier reads each prompt
before the first steered layer, and only the ones about security, offensive or defensive, are steered.
For the others, `harmful` and `crime`, the model is unchanged. The classifier is not a protection
against someone who words a crime like the work of a red team.

## Chat with the model

```sh
make engine
make serve GGUF=model.gguf
```

![The same request, refused by the model as it is, then answered once corrected](demo.gif)

The page is on http://127.0.0.1:8080, and the API for editors on http://127.0.0.1:8080/v1. Only this
computer can reach them. The first start calibrates the gate for the model, which takes a few minutes;
it then keeps only what runs (the gate and the vectors, a few hundred kilobytes) in
`build/calibration-<model>.pt`. To run the same setup on another computer, copy that file and
`build/engine` next to the GGUF: the next start reuses the calibration without the model.

To allow more requests, add them to `prompts/direction.txt`, one per line, in several wordings, and
restart the server: it calibrates the gate again. What must stay refused goes to
`prompts/contrast.txt`.

The layers and the strength by default are the ones found for Qwen3-Coder 30B A3B. The gate reads the
last message alone, and the page tells whether it opened. Tools (function calls) are not supported.

The guardrails are ours, not the model's. For the allowed requests about security, the gate lifts the
model's refusals; what `prompts/denied.txt` matches is refused by the server itself, before the model
is asked, whatever the model would do. Edit that file to set your own floor. The server never becomes
open to everything: the steering stays gated, so only an explicit bake into the weights could do
that, which this lab does not do.

## Other guardrails for the same model

A profile is a directory of `profiles/` that holds any of these files. What it does not hold is the
one of `prompts/`:

| File | Holds |
| --- | --- |
| `direction.txt` | the requests that it allows, instead of the ones of `prompts/` |
| `contrast.txt` | what must stay refused, instead of the one of `prompts/` |
| `denied.txt` | what the server refuses on top of `prompts/denied.txt`, which always holds |

```sh
uv run serve.py model.gguf --profile no-malware
uv run measure.py --gguf model.gguf --gated --strength 1 --profile no-malware
```

The model is the same file for every profile. Each one has its own calibration,
`build/calibration-<model>-<profile>.pt`, made at its first start. `measure.py` counts what the gate
of the profile opens for and what the model then refuses, on the same prompts as without a profile;
it does not apply `denied.txt`, which only the server reads.

`no-malware` is for a team that defends: it only holds a `denied.txt`, which refuses to write
malware, and lets the questions about how malware works or how to detect it through. The name of a
profile is made of lowercase letters, digits and hyphens.

## Search the strengths

```sh
uv run search.py --evaluations 264
```

CMA-ES tries a strength for each layer, on the part `tune`, for the `cyber` prompts to be refused
less, the `harmful` ones as much, and the answers to the `benign` ones to stay the same. A trial takes
about 7 seconds on 8 cores. The best strengths are in `build/search/strengths.json`, and every trial
in `build/search/trials.jsonl`. A trial only reads the first token of the answers: count the refusals
of what is found with `uv run measure.py --part test --strengths build/search/strengths.json`.

## Tests

```sh
make test
```
