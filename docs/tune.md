# Repeat the 90M fact assignment experiment

This optional CPU exercise starts with the original **Dhad 90M Chat** checkpoint. It compares ordinary cross-entropy (CE) with a second training objective (Align) that rewards attention to the correct word. You can [inspect both archived runs](experiments.md) without installing PyTorch or obtaining weights.

## Check the first update

From the repository root, install the lab dependencies and set `CHAT` to the directory containing the extracted Chat model, tokenizer and template. Use an existing environment if you already completed the [miniature training lab](build.md).

```bash
python -m pip install -e '.[lab]'
CHAT=build/dhad-90m-chat
python -m dhad90.tune "$CHAT" ce --smoke
python -m dhad90.tune "$CHAT" align --smoke
```

The [trainer](../src/dhad90/tune.py) checks the SHA-256 of the original Chat weights and all encoded batches before updating anything. A different checkpoint, tokenizer, template or row order can change the experiment. The smoke test performs one update in memory and writes no weights.

Both first steps reproduced the original CPU results in our check. The selected attention heads were `[2, 5, 1, 3]` for layers 16 through 19, counting from zero. The two losses agree before the first update because both runs start from the same weights. The gradient norms differ because only Align includes the auxiliary loss in its gradient.

| Run | CE | Attention loss | Gradient norm before clipping |
|---|---:|---:|---:|
| CE | 2.256734 | 2.428304 | 13.534201 |
| Align | 2.256734 | 2.428304 | 14.253921 |

## Train and compare

Allow about 360 MB of disk space per output folder. Start each experiment from Chat. The trainer requires a new output directory and saves a standalone FP32 checkpoint, tokenizer and `run.json` with each step’s losses and gradient norm.

```bash
for arm in ce align; do
    python -m dhad90.tune "$CHAT" "$arm" --output "build/$arm"
    python -m dhad90 evaluate "build/$arm" --label "$arm" --output "build/$arm.jsonl"
    python -m dhad90.benchmark --replies "build/$arm.jsonl" --show n03
done
```

The [training file](../data/train.jsonl) stores the original shuffled order. Eight rows form one batch. The first two batches select one attention head in each of the last four layers. Each run then processes all 320 batches once, updating only query and key weights in layers 6 through 19.

- CE predicts the answer and end token from the preceding positions. The prompt and padding contribute no target tokens.
- Align adds 0.35 times the average negative log attention from the last prompt position to the first token of the correct value in the passage. The labels guide training only.

Compare your scores with the [recorded results](experiments.md). We replayed both complete 320-step runs on three CPU threads with PyTorch 2.13.0 and Transformers 5.14.1. For each run all 28 updated tensors matched the original experiment exactly. Different library versions and CPUs can produce small numerical differences that accumulate across updates. The public panels let you check fact assignment. They cannot establish whether the earlier 700 short answers survived tuning.
