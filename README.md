![مَلَكَةُ الضَّادِ · Dhad 90M. Validation loss fell from 3.924 to 3.244 over the recorded checkpoints.](assets/malakah.svg)

# مَلَكَةُ الضَّادِ · Malakah

**Build a small Arabic language model. Find out what it learned by changing a single word.**

[اقرأ بالعربية](README.ar.md) · [CPU tutorial](docs/build.md) · [Architecture](docs/architecture.md) · [Experiments](docs/experiments.md) · [Data and rights](docs/data.md) · [Model card](docs/models.md)

We trained **Dhad 90M** from random weights on three billion Arabic tokens. Its [validation loss](data/pretraining.csv) kept falling. It still repeated paragraphs, answered writing requests with a few words and confused which person owned which fact. This repository lets you investigate those failures, inspect the actual replies and build a small decoder yourself.

The name comes from Ibn Khaldun’s discussion of language as a skill acquired through practice in the [Muqaddimah](https://rosettalibrary.com/read/muqaddimah/ar/199). The question for Dhad is how to tell when practice carries over to a new example.

## Try an experiment in 30 seconds

Python 3.10+ is enough. These commands score **1,536 recorded generations**. They need no GPU, API key, model download or Python packages.

```bash
git clone https://github.com/h9-tec/malakah.git
cd malakah
python3 src/dhad90/benchmark.py --show n03
```

> الرياضة المفضلة لدى أنس هي التنس، أما سمير فرياضته المفضلة هي الجري.
>
> ما الرياضة التي يفضلها أنس؟ اكتب اسمها في كلمة واحدة.

Anas likes tennis. Samir likes running. Ask about Samir instead. Swap the sports. Reverse the order of the people. These three changes give **eight** versions of one situation. A model that always copies the first sport can get four right.

| On 32 freshly written situations | Correct answers | All eight correct | Earlier short-answer test |
|---|---:|---:|---:|
| Chat, before focused training | 77 / 256 | 2 / 32 | **400 / 700** |
| CE, trained on the answer | **177 / 256** | **16 / 32** | 393 / 700 |
| Align, with extra attention supervision | 176 / 256 | 15 / 32 | 391 / 700 |

**Now try `--show n27`.** The CE model answered الشاي (tea) eight times. The questions asked who added mint or cardamom. The extra training helped on sports but failed here. Both trials also lost some earlier skills. [Read the error analysis and the criteria we set before training.](docs/experiments.md)

The first two columns are reproducible from this checkout. The last column comes from a separate historical evaluation. These small development sets measure one skill. They cannot tell you how well Dhad speaks Arabic overall.

## Train your own miniature model

[Download the classroom checkpoint](https://github.com/h9-tec/malakah/releases/tag/v0.1.0) or reproduce it in 100 CPU updates.

From the cloned directory on Linux or macOS, run the following in a fresh environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[lab]'
python -m dhad90.lab --output build/tiny
python -m dhad90 ask build/tiny 'يسكن زاهر في نزوى بينما يسكن رياض في مطرح. أين يسكن زاهر؟'
```

The exercise trains a tokenizer, pretrains a **246,240-parameter** decoder and tunes it on short answers. It fits on a CPU and produces a local Safetensors checkpoint. Expect fragments or early stops. The [walkthrough](docs/build.md) shows how to inspect the labels, compare checkpoints and change the training data. The `ask` command generates directly from the model and never reads the reference answers.

## Study the 90M run

| Question | Start here |
|---|---|
| What is inside a 20-layer decoder? | [Count all 89,234,496 parameters](docs/architecture.md) · [Read the PyTorch implementation](src/dhad90/decoder.py) |
| How did Arabic become tokens? | [Inspect byte-pair merges, digits and Arabic morphology](docs/architecture.md#the-arabic-tokenizer) |
| Why did fewer repetitions still produce weak prose? | [Compare decoding, loss functions and answer lengths](docs/experiments.md#how-earlier-failures-shaped-the-test) |
| How did we train and test fact assignment? | [Explore the data](data/README.md) · [Compare the two objectives](docs/tune.md) |
| What can I reproduce or redistribute? | [Checkpoint status](docs/models.md) · [Data provenance](docs/data.md) · [Source ledger](data/sources.json) |

**Release status.** The teaching materials, synthetic examples, evaluation code and recorded replies are public. The four 90M research checkpoints and their learned tokenizer are held for source-rights review. The [model card](docs/models.md) lists the exact files, checksums and verification steps. The historical corpora remain with their publishers.

## Reuse and contribute

[Apache 2.0](LICENSE) covers the original code. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) covers original documentation, diagrams and examples. Third-party material retains its own terms. These grants exclude the weights and learned tokenizers. See [NOTICE](NOTICE) for attribution.

A useful first contribution is a new Arabic passage that exposes a failure while changing just one detail. [See how to propose and test one.](CONTRIBUTING.md)
