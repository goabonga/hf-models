---
license: mit
language:
  - en
pipeline_tag: text-generation
tags:
  - flipper-zero
  - microcontroller
  - tinyml
  - llama2.c
datasets:
  - goabonga/flipper-llm
---

# flipper-llm

Language models small enough to answer questions on a
[Flipper Zero](https://flipper.net) itself: a Cortex-M4 at 64 MHz with 256 KB of
RAM. Each one has 78,000 parameters, is a file of 86 KB, and knows a single
subject.

| File | Knows |
| --- | --- |
| `Sub-GHz.tlm` | The protocols the Flipper decodes, the bands, what a frequency is used for, the Sub-GHz app |
| `GPIO.tlm` | The pins, their functions and the GPIO app |
| `BadUSB.tlm` | The commands and keys of the scripts, the keyboard layouts, the BadUSB app |
| `RFID.tlm` | The 125 kHz tags, what can be written or emulated, the RFID app |
| `NFC.tlm` | The cards, what can be written or emulated, the transit cards, the NFC app |
| `Infrared.tlm` | The protocols, the remotes and the Infrared app |
| `WiFi Board.tlm` | The pages and the commands of the Wi-Fi board |
| `Flipper.tlm` | The settings, the buttons, the updates and what to do when it is stuck |
| `iButton.tlm` | The keys, what can be written or emulated, the iButton app |
| `U2F.tlm` | The security key: registering, signing in, the files, the messages |
| `Bluetooth.tlm` | Pairing, the phone and the modes of the Remote app |

`scores/` holds the score of each file: the share of right answers to questions worded in a way the
model has not learnt, the `test` split of the
[dataset](https://huggingface.co/datasets/goabonga/flipper-llm). It is measured on the file itself,
with its rounded weights, and says which commits of the dataset and of the
[code](https://github.com/goabonga/hf-models/tree/main/projects/flipper-llm/jobs) made it.

## Limits

- A wrong answer looks as confident as a right one: check what matters.
- A model only knows the answers of its subject, word for word. It says that it
  does not know the rest, when it recognizes it.
- The questions are in English.

## Prompt

A question in lowercase letters, digits and spaces, then a new line. The model
writes the answer, then the end token. Take the likeliest token each time. The
question and its answer hold in 96 tokens.

```
is princeton static
```

## Architecture

A Llama with the layout of [llama2.c](https://github.com/karpathy/llama2.c): 3
layers of 48 dimensions, 96 in the feed-forward, 4 heads, 2 key and value heads,
and a vocabulary of 320 byte pairs. The embeddings are also the output matrix.

## Format

`transformers` does not read a `.tlm` file. It is made to be streamed from an SD
card, and all its values are little endian:

1. the header: `TLM1`, then nine `u32`: dimensions, hidden dimensions, layers,
   heads, key and value heads, size of the vocabulary, longest context, bytes of
   the vocabulary, offset of the weights;
2. the vocabulary, for each token: its score (`f32`), its length (`u8`), its bytes;
3. padding to 4 bytes, then the gains of the RMS norms (`f32`): attention and
   feed-forward of each layer, and the last one;
4. padding to 512 bytes, then the matrices: `wq wk wv wo w1 w3 w2` for each layer,
   and the embeddings.

A matrix is a list of rows, each of them a scale (`f32`) and one `i8` per column.
Every group of 4 columns is stored in the order 0 2 1 3, which the Cortex-M4
unpacks as pairs.
