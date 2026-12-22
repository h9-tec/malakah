# Two people, one attribute

Each Arabic passage gives two fictional people a different value of the same attribute. Ask about one person, change a single detail, then check the answer again. The names, situations and labels are synthetic. The [experiment notes](../docs/experiments.md) walk through a successful case and a failure.

| File | Records | Intended use |
|---|---:|---|
| [train.jsonl](train.jsonl) | 2,560 | 320 training scenarios covering 16 topics and 109 names |
| [fresh.jsonl](fresh.jsonl) | 256 | 32 separately written scenarios with new wording |
| [matched.jsonl](matched.jsonl) | 256 | 32 scenarios using the training templates with new names and value pairs |
| [replies.jsonl](replies.jsonl) | 1,536 | Greedy generations from the Chat parent and its two experimental descendants, CE and Align |

## Read one row

`group` identifies a scenario. The last three digits of `id` indicate three independent changes. In `n03-010`, the middle digit exchanges the sports while keeping the names in the original order and asking about the original person.

| Digit | Field | 0 | 1 |
|---|---|---|---|
| First | `order` | Person A appears first | Person B appears first |
| Second | `swap` | A owns the first value | A owns the second value |
| Third | `subject` | Ask about A | Ask about B |

Person A and the first value are defined by the `000` row. Each group includes all eight combinations. During training we shuffled the four passages per scenario and kept both questions about each passage adjacent. The file preserves the exact order used in the experiment.

Give the model **only `question`** as a fresh user turn. This field contains the passage and the request. Use `answer` for supervision or scoring. The field `other` holds the rival value for error analysis. Never include either label in the input.

## Score new generations

Write one JSON object per line per model and question. A real example from the archive follows.

```json
{"model":"parent","id":"n01-000","text":" مسقط","stopped":true,"tokens":1}
```

Preserve the generated text, including spaces. The generation budget is 16 tokens including the end-of-sequence token (EOS). Set `stopped` to true only if EOS appeared. Exclude EOS from `tokens` and `text`. The [scorer](../src/dhad90/benchmark.py) requires a natural stop and a whole-answer match. It applies Unicode NFC, removes Arabic vowel marks and tatweel, normalizes whitespace and discards a final period. Extra words fail.

From the repository root, supply all 512 IDs once per model.

```bash
PYTHONPATH=src python -m dhad90.benchmark --replies my-replies.jsonl --show n03
```

To score one panel programmatically, pass complete groups to `summarize` with one model's responses.

```python
from pathlib import Path
from dhad90.benchmark import read_rows, summarize

questions = read_rows(Path("data/fresh.jsonl"))
ids = {q["id"] for q in questions}
archive = read_rows(Path("data/replies.jsonl"))
outputs = [r for r in archive if r["model"] == "ce" and r["id"] in ids]
print(summarize(questions, outputs))
```

## Separation and reuse

Both panels exclude the training names and unordered pairs of values. Individual words can recur. Two pairs occur in both panels. Report them separately. The original overlap scan found no complete test prompts or passages in the trial training set, five earlier supervised datasets or the checked 3,000,041,472 pretraining tokens. Partial matches and paraphrases remain possible.

The original scenarios are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [NOTICE](../NOTICE) for attribution and the scope of that grant. These files contain no copies of the historical pretraining corpora.

## Historical records

[pretraining.csv](pretraining.csv) contains the twelve Base D milestone measurements used for the chart. Each row records cumulative optimizer steps, cumulative next-token targets and held-out loss. [sources.json](sources.json) tracks dataset inputs, checksums and missing provenance. See the [data guide](../docs/data.md) for the training mixtures and upstream terms.
