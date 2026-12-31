# The lab of moe-ablation

Measures, on a computer, what a mixture of experts refuses to answer, and corrects it.

| File | Holds |
| --- | --- |
| `refusal.py` | tells a refusal from an answer, by the words that it starts with |
| `steering.py` | the direction of the refusals in what the attention layers are given, and its subtraction |
| `prompts.py`, `prompts/` | the prompts: legitimate requests about security, written here, and the harmful and benign ones of [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors), cut into parts for the direction, the tuning and the test |

## Tests

```sh
make test
```
