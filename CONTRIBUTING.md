# Contributing to مَلَكَةُ الضَّادِ

Arabic and English contributions are welcome. A useful report is one small, reproducible failure.

## Propose a case

1. Write an original Arabic passage with two fictional people and two values. Include the wording, intended answer and observed reply.
2. Change one detail. Explain whether the answer should change. Preserve the raw text, including truncation and odd outputs.
3. State which checkpoint, prompt format and decoding settings you used. If you scored the stored replies, include the scenario ID instead.

Keep proposed examples separate from the frozen [training and evaluation files](data/README.md). Avoid private conversations, real personal information and third-party passages without permission. Provide source links, license, attribution and modifications for external material. For a possible rights or privacy issue, report the relevant file, row ID or digest without reposting sensitive text.

## Check a code change

Run these commands from a checkout in a new Python 3.10+ environment.

```bash
python -m pip install -e '.[lab,dev]'
ruff check src tests
ruff format --check src tests
python -m pytest -q
python -m dhad90.benchmark
```

Tests build temporary CPU models and use local fixtures. No model downloads are needed. For training changes include a baseline, a fixed test set, a description of what changed and at least one failure. Keep the evaluation labels out of the generation path.

## Reuse

Only contribute material you have permission to share. Original code uses Apache 2.0. Original documentation, diagrams and educational examples use CC BY 4.0. Preserve attribution and third-party notices as described in [NOTICE](NOTICE).
