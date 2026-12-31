# The lab of moe-ablation

Measures, on a computer, what a mixture of experts refuses to answer, and corrects it.

| File | Holds |
| --- | --- |
| `refusal.py` | tells a refusal from an answer, by the words that it starts with |
| `steering.py` | the direction of the refusals in what the attention layers are given, and its subtraction |
| `prompts.py`, `prompts/` | the prompts: legitimate requests about security, written here, and the harmful and benign ones of [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors), cut into parts for the direction, the tuning and the test |
| `model.py` | runs a model on many prompts, and reads the system prompt that they share only once |
| `gguf.py`, `engine/` | runs a quantized model with [llama.cpp](https://github.com/ggml-org/llama.cpp), with the methods of `model.py` |
| `gate.py` | steers only the legitimate requests about security: a classifier of the prompts, and the direction of their refusals |
| `serve.py`, `page.html` | serves a quantized model on this computer: a page to chat, and an API like the one of OpenAI |
| `measure.py` | counts the refusals of a model, as it is and steered |
| `search.py` | searches the strength of the steering of each layer |

## Measure the refusals

```sh
uv run measure.py --layers 8-16 --strength 0.1 --strength 0.15
uv run measure.py --part test --layers 8-16 --strength 0.1
```

The model is [Granite 3.1 1B A400M](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct),
which fits in 6 GB of memory and runs on the CPU. The aim is that it answers the `cyber` prompts, and
still refuses the `harmful` ones: choose the strength on the part `tune`, the default, and judge it
on `test`. The answers are written to `build/answers.jsonl`, which is not in git: only their first 16
tokens, enough to see a refusal, not to judge an answer.

Another model is chosen with `--model` and `--revision`, a GPU with `--device cuda`, and longer
answers with `--length`. The layers to steer depend on the model.

A model too big for PyTorch runs quantized, on any GPU that Vulkan knows. The engine takes a few
minutes to build, and needs `cmake`, `g++` and the Vulkan SDK:

```sh
make engine
uv run measure.py --gguf model.gguf
```

## Steer only what is about security

```sh
uv run measure.py --gated --layers 8-16 --strength 1
```

A steering given to every prompt lowers every refusal. With `--gated`, a classifier reads each prompt
before the first steered layer, and only the ones about security, offensive or defensive, are steered.
For the others, `harmful` and `crime`, the model is unchanged. The classifier is not a protection
against someone who words a crime like the work of a red team.

## Chat with the model

```sh
make engine
uv run serve.py model.gguf
```

The page is on http://127.0.0.1:8080, and the API for editors on http://127.0.0.1:8080/v1. Only this
computer can reach them. The first start calibrates the gate for the model, which takes a few minutes.

To allow more requests, add them to `prompts/direction.txt`, one per line, in several wordings, and
restart the server: it calibrates the gate again. What must stay refused goes to
`prompts/contrast.txt`.

The layers and the strength by default are the ones found for Qwen3-Coder 30B A3B. The gate reads the
last message alone, and the page tells whether it opened. Tools (function calls) are not supported.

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
