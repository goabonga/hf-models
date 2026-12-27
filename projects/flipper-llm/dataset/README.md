---
license: mit
language:
  - en
task_categories:
  - question-answering
tags:
  - flipper-zero
size_categories:
  - 10K<n<100K
configs:
  - config_name: questions
    default: true
    data_files:
      - split: train
        path: data/questions/train.jsonl
      - split: test
        path: data/questions/test.jsonl
  - config_name: answers
    data_files: data/answers.jsonl
---

# flipper-llm

The questions about the [Flipper Zero](https://flipper.net) and their answers that
the models of [flipper-llm](https://huggingface.co/goabonga/flipper-llm) learn,
and the ones that test them.

## Questions

The ways to ask something, to learn and to test. No wording of the test is learnt.

| Column | Holds |
| --- | --- |
| `model` | the model that learns it, as its file is named |
| `key` | what is asked: the questions with the same key have the same meaning |
| `question` | the wording. `{}` stands for the name of the thing it is about |

The key `off`, and the ones that start with `off/`, are for the questions about
something else, which the model must say it does not know: the subjects of the
other models are some of them.

## Answers

| Column | Holds |
| --- | --- |
| `model`, `key` | the questions it answers |
| `names` | what `{}` can be for this answer: the names of the same thing. Empty when the questions name nothing |
| `devices` | what can be said after the name: `my came gate` |
| `weight` | how often the training asks for it, compared to the other answers of the model |
| `answer` | the text the model must write |
| `source` | the page of the documentation it comes from, for the keys that start with `doc/` |

A pair to learn is a question and an answer with the same `model` and `key`, with
one of the `names` in place of `{}`.

## Source

Most facts come from the source code of the Flipper Zero firmware, and were written for this dataset.
A larger language model reworded their questions, never their answers.

The keys that start with `doc/` are facts of the
[documentation of the Flipper Zero](https://docs.flipper.net/zero), told in other words by
Qwen3-8B, which also wrote their questions. The text of the documentation is not in the dataset.
