<p align="center">
  <img src="assets/malakah.svg" width="100%" alt="مَلَكَةُ الضَّادِ, Malakah: Ibn Khaldun’s word for a skill acquired through practice. Below the title is one Arabic sentence about Anas, who likes tennis, and Samir, who likes running, with the two sports exchanged above the line in red.">
</p>

# Malakah · مَلَكَةُ الضَّادِ

**Build a small Arabic language model. Find out what it learned by changing a single word.**

[![CPU checks](https://github.com/h9-tec/malakah/actions/workflows/checks.yml/badge.svg)](https://github.com/h9-tec/malakah/actions/workflows/checks.yml)
[![Models on Hugging Face](https://img.shields.io/badge/models-Hugging%20Face-2C5FA8?labelColor=231F1A)](https://huggingface.co/collections/HeshamHaroon/malakah-dhad-90m-6b2a6ada5e9fcb5fd8b2b1ce)
[![Code: Apache 2.0](https://img.shields.io/badge/code-Apache%202.0-A0700A?labelColor=231F1A)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/docs-CC%20BY%204.0-A0700A?labelColor=231F1A)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-2C5FA8?labelColor=231F1A)](pyproject.toml)

[Models](#the-models) · [CPU tutorial](docs/build.md) · [Architecture](docs/architecture.md) · [Experiments](docs/experiments.md) · [Data and rights](docs/data.md) · [Model card](docs/models.md) · [اقرأ بالعربية](README.ar.md)

We trained **Dhad 90M** from random weights on three billion Arabic tokens. Its [validation loss](data/pretraining.csv) kept falling. It still repeated paragraphs, answered writing requests with a few words and confused which person owned which fact. This repository lets you investigate those failures, inspect the actual replies and build a small decoder yourself.

The name comes from Ibn Khaldun’s discussion of language as a skill acquired through practice in the [Muqaddimah](https://rosettalibrary.com/read/muqaddimah/ar/199). The question for Dhad is how to tell when practice carries over to a new example.

<table>
  <tr><th align="left">Model</th><td>A dense causal decoder with 89,234,496 parameters, trained from random weights</td></tr>
  <tr><th align="left">Shape</th><td>20 layers, width 576, nine query heads reading three key and value heads, 2,048-token context</td></tr>
  <tr><th align="left">Tokenizer</th><td>dhad-32k, a 32,000-entry byte-level BPE whose merges were learned inside Arabic morphological boundaries</td></tr>
  <tr><th align="left">Pretraining</th><td>3,000,041,472 tokens in 45,777 updates. Validation loss fell from 3.9241 to 3.2442</td></tr>
  <tr><th align="left">Checkpoints</th><td>Base D, Chat, CE and Align, plus a 246,240-parameter classroom model, all on Hugging Face</td></tr>
  <tr><th align="left">Evidence</th><td>1,536 recorded generations that you can score again on a laptop, with no GPU and no download</td></tr>
</table>

## Contents

1. [The models](#the-models)
2. [Try an experiment in 30 seconds](#try-an-experiment-in-30-seconds)
3. [Train your own miniature model](#train-your-own-miniature-model)
4. [Inside Dhad 90M](#inside-dhad-90m)
5. [How Dhad was trained](#how-dhad-was-trained)
6. [What worked and what failed](#what-worked-and-what-failed)
7. [Study the 90M run](#study-the-90m-run)
8. [Repository map](#repository-map)
9. [Reuse and contribute](#reuse-and-contribute)

## The models

All five checkpoints are on Hugging Face, in [one collection](https://huggingface.co/collections/HeshamHaroon/malakah-dhad-90m-6b2a6ada5e9fcb5fd8b2b1ce). Each repository holds a complete model, its configuration and its tokenizer.

| Model | Task | Starting point | Storage | License |
|---|---|---|---|---|
| [Dhad 90M Base D](https://huggingface.co/HeshamHaroon/dhad-90m-base) | Predict the next token, historical run D at step 45,777 | Random weights | BF16 | CC BY-NC 4.0 |
| [Dhad 90M Chat](https://huggingface.co/HeshamHaroon/dhad-90m-chat) | Answer prompts after four epochs of supervised tuning | Base D | BF16 | CC BY-NC 4.0 |
| [Dhad 90M CE](https://huggingface.co/HeshamHaroon/dhad-90m-ce) | Answer one-attribute questions with standard cross-entropy | Chat | FP32 | CC BY-NC 4.0 |
| [Dhad 90M Align](https://huggingface.co/HeshamHaroon/dhad-90m-align) | Same questions with an additional attention loss | Chat | FP32 | CC BY-NC 4.0 |
| [Dhad Classroom](https://huggingface.co/HeshamHaroon/dhad-classroom) | A 246,240-parameter teaching model that you can retrain in 100 CPU updates | Random weights, independent of the 90M run | FP32 | Apache 2.0 |

The scenarios and the recorded replies are also a dataset: [malakah-swap-test](https://huggingface.co/datasets/HeshamHaroon/malakah-swap-test).

Ask CE the sports question on a CPU. Use Python 3.10+ with PyTorch and Transformers.

```bash
python -m pip install 'torch>=2.5,<3' 'transformers>=4.57,<6' 'jinja2>=3.1,<4' 'safetensors>=0.5,<1'
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "HeshamHaroon/dhad-90m-ce"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(
    repo, dtype=torch.float32, use_safetensors=True
).eval()

question = (
    "الرياضة المفضلة لدى أنس هي التنس، أما سمير فرياضته المفضلة هي الجري.\n"
    "ما الرياضة التي يفضلها أنس؟ اكتب اسمها في كلمة واحدة."
)
prompt = tok.apply_chat_template(
    [{"role": "user", "content": question}],
    tokenize=False, add_generation_prompt=True,
)
inputs = tok(prompt, add_special_tokens=False, return_token_type_ids=False, return_tensors="pt")
with torch.inference_mode():
    output = model.generate(
        **inputs, do_sample=False, max_new_tokens=16,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
    )
reply = output[0, inputs.input_ids.shape[1]:]
print(repr(tok.decode(reply, skip_special_tokens=True)))
```

The recorded reply is **التنس**. Change `repo` to `HeshamHaroon/dhad-90m-chat` and the recorded reply is **كرة**. The passage says التنس.

All four research models are experimental. They can invent answers, mix up people, repeat passages and stop too early. They should not be used for decisions about people or as reliable sources of facts. The [model card](docs/models.md) lists the exact files, checksums and verification steps.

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

<p align="center">
  <img src="assets/eight-questions.svg" width="100%" alt="One situation, eight questions. The sports passage in four forms: as written, with the sports exchanged, with the people in reverse order, and with both changes. Each form is asked about Anas and about Samir. A model that always answers with the first sport is right four times out of eight, so a situation counts only when all eight answers are right.">
</p>

| On 32 freshly written situations | Correct answers | All eight correct | Earlier short-answer test |
|---|---:|---:|---:|
| Chat, before focused training | 77 / 256 | 2 / 32 | **400 / 700** |
| CE, trained on the answer | **177 / 256** | **16 / 32** | 393 / 700 |
| Align, with extra attention supervision | 176 / 256 | 15 / 32 | 391 / 700 |

<p align="center">
  <img src="assets/results.svg" width="100%" alt="Thirty-two fresh situations, eight questions each. Every recorded answer is drawn as a circle, with a dot when the reply matched the reference. Chat matched 77 of 256 answers and completed 2 of 32 situations. CE matched 177 and completed 16. Align matched 176 and completed 15. In situation n03 Chat missed all eight and CE got all eight. In n27 CE answered the tea eight times.">
</p>

**Now try `--show n27`.** The CE model answered الشاي (tea) eight times. The questions asked who added mint or cardamom. The extra training helped on sports but failed here. Both trials also lost some earlier skills. [Read the error analysis and the criteria we set before training.](docs/experiments.md)

The first two columns are reproducible from this checkout. The last column comes from a separate historical evaluation. These small development sets measure one skill. They cannot tell you how well Dhad speaks Arabic overall.

## Train your own miniature model

[Download the classroom checkpoint](https://huggingface.co/HeshamHaroon/dhad-classroom) or reproduce it in 100 CPU updates.

From the cloned directory on Linux or macOS, run the following in a fresh environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[lab]'
python -m dhad90.lab --output build/tiny
python -m dhad90 ask build/tiny 'يسكن زاهر في نزوى بينما يسكن رياض في مطرح. أين يسكن زاهر؟'
```

The exercise trains a tokenizer, pretrains a **246,240-parameter** decoder and tunes it on short answers. It fits on a CPU and produces a local Safetensors checkpoint. Expect fragments or early stops. The [walkthrough](docs/build.md) shows how to inspect the labels, compare checkpoints and change the training data. The `ask` command generates directly from the model and never reads the reference answers.

## Inside Dhad 90M

Dhad is a dense, causal Transformer trained from random initialization. Every token passes through the same 20 decoder blocks. The model uses the Llama architecture for interoperability with Transformers. We initialized the weights ourselves, including the Arabic word-piece embeddings.

<p align="center">
  <img src="assets/architecture.svg" width="100%" alt="Inside Dhad 90M. A token passes through a 32,000 by 576 embedding, twenty identical decoder blocks, a final RMSNorm and the same embedding table again to score the next token. Each block has grouped-query attention with nine query heads reading three key and value heads, and a SwiGLU feed-forward path of width 1,536. The tokenizer splits وسيكتبونها into three pieces and writes every digit of 2026 as its own token. Parameters: embedding 18,432,000, attention 17,694,720, feed-forward 53,084,160, RMSNorm scales 23,616, total 89,234,496.">
</p>

| Component | Calculation | Parameters |
|---|---|---:|
| Token embedding and tied output | 32,000 × 576 | 18,432,000 |
| Attention per block | 2 × 576² + 2 × 576 × 192 | 884,736 |
| Feed-forward per block | 3 × 576 × 1,536 | 2,654,208 |
| Two RMSNorm scales per block | 2 × 576 | 1,152 |
| All 20 blocks | 20 × 3,540,096 | 70,801,920 |
| Final RMSNorm | 576 | 576 |
| **Total** | **18,432,000 + 70,801,920 + 576** | **89,234,496** |

The `90M` in the name rounds the total. [Count the parameters yourself](docs/architecture.md#count-the-parameters) or [read the PyTorch decoder](src/dhad90/decoder.py).

### The Arabic tokenizer

**dhad-32k** is a byte-level byte-pair encoding (BPE) tokenizer with 32,000 entries including five reserved IDs. It was trained on a separate [377,607-document sample](docs/data.md). A complete alphabet of 256 byte symbols lets it encode unfamiliar strings without an unknown token.

During fitting, CAMeL Tools proposed clitic boundaries and the merges were learned within the resulting pieces. This follows the idea in [MorphBPE](https://arxiv.org/abs/2502.00894). Each digit is split separately. No morphological analyzer runs at inference.

| Input | Actual Dhad token IDs |
|---|---|
| ضاد | `318, 340` |
| أين تسكن مريم؟ | `7134, 17275, 6121, 540` |
| عام 2026 | `637, 225, 22, 20, 22, 26` |
| وسيكتبونها | `2136, 1018, 10119` |

[Inspect byte-pair merges, digits and Arabic morphology.](docs/architecture.md#the-arabic-tokenizer)

## How Dhad was trained

<p align="center">
  <img src="assets/training.svg" width="100%" alt="Three billion tokens, twelve checkpoints. Held-out loss of Base D fell from 3.9241 after 250 million tokens to 3.2442 after 3,000,041,472. Two continuations of 250 million more tokens each ended at 3.3061 and 3.3017, both worse than the base. Chat was tuned from Base D, and CE and Align were each tuned from Chat.">
</p>

1. **Learn the tokenizer.** The sampler recorded 202,921 FineWeb2-HQ documents, 151,380 Shamela pages, 22,807 Arabic Wikipedia articles and 499 Hindawi books.
2. **Pretrain Base D.** Each update predicted 32 × 2,048 next-token targets. Across 45,777 updates that gives **3,000,041,472 targets**. AdamW used betas (0.9, 0.95), gradient clipping at 1.0 and weight decay 0.1 on matrices other than the tied embedding. The learning rate rose to 0.0003 over the first 2% of updates, then followed cosine decay to 0.00003.
3. **Teach Chat to answer.** Chat started from Base D. Its **45,663 turns** contain 2,092,688 tokens including prompts. Only the final reply and end marker contributed to the supervised loss, for **499,737 target tokens**.
4. **Isolate one skill.** CE and Align each started from Chat. Both used the same 320 groups of eight synthetic prompts, with 2,560 examples in total. They updated the query and key projection weights in layers 6 through 19, counting from zero, which trains 6,193,152 of 89,234,496 parameters.

<p align="center">
  <img src="assets/data-sources.svg" width="100%" alt="What Base D read: 3,000,041,472 tokens in six packs. web5 and web11, two Arabic FineWeb2 files, 1,122,936,181 tokens. legacy_ar, seven earlier shards drawn from FineWeb2-HQ, Wikipedia, Shamela, Hindawi and Tashkeel, 902,038,786. edu1, Arabic translations of FineWeb-Edu, 573,324,149. curated, 382,343,163. hq50, 11,624,536. prose, 7,774,657. Shamela and Tashkeel have unresolved rights.">
</p>

Each source keeps its own terms. The [data guide](docs/data.md) credits every publisher, states the license label each one shows and names the two sources whose rights are unresolved. The [source ledger](data/sources.json) records links, file hashes, mixtures and known gaps.

## What worked and what failed

Lower next-token loss did not guarantee that the model could write a coherent paragraph. These are the trials behind that sentence. [The experiment notes](docs/experiments.md) give the settings and the full tables.

| What we tried | What happened |
|---|---|
| More pretraining | Two separate continuations gave the same starting base 250,019,840 more targets each. A random control reached 3.3061 and the more aggressively filtered mix reached 3.3017. Both were worse than the starting base at 3.2442. We kept the original base. |
| A different decoder | Greedy decoding repeated a six-word span in 63 of 64 replies. Blocking repeated four-token sequences cut that to 4 and top-p sampling to 3. They passed 0, 0 and 2 of 64 writing reviews. |
| A penalty on repeated tokens | Both penalties made artificial loops less likely to continue. They also made every one of 24 intentional repetitions less likely. Each run still repeated phrases in at least 31 of 32 replies. |
| Chat tuning | On 32 requests for two or three sentences, the raw base repeated six-word spans in 30 replies and Chat in only one. Yet Chat gave fewer than ten words 18 times. In its training mix, 42,259 of 45,663 replies had fewer than ten normalized words. |
| Two attributes at once | Single facts improved from 46 to 69 out of 192. Only one of 96 combined requests produced both words in order. |
| One attribute, with CE or Align | Complete situations on the fresh panel rose from 2 to 16 and 15 of 32. On 700 earlier questions CE lost 31 previously correct answers and gained 24. Align lost 35 and gained 26. |

Before training we required 231/256 individual answers and 26/32 complete scenarios on **each** panel. We also required no net loss on the 700 questions, at most seven lost successes and no task declining by more than two. **Both experiments fell short.** Neither qualified for adding a second attribute.

All writing reviews summarized here used AI reviewers. No human ratings support these figures. Each one-attribute trial used one training order, and the development panels are small. Use these results to design a new test. A claim about general Arabic ability needs fresh tasks and independent review.

## Study the 90M run

| Question | Start here |
|---|---|
| What is inside a 20-layer decoder? | [Count all 89,234,496 parameters](docs/architecture.md) · [Read the PyTorch implementation](src/dhad90/decoder.py) |
| How did Arabic become tokens? | [Inspect byte-pair merges, digits and Arabic morphology](docs/architecture.md#the-arabic-tokenizer) |
| Why did fewer repetitions still produce weak prose? | [Compare decoding, loss functions and answer lengths](docs/experiments.md#how-earlier-failures-shaped-the-test) |
| How did we train and test fact assignment? | [Explore the data](data/README.md) · [Compare the two objectives](docs/tune.md) |
| What can I reproduce or redistribute? | [Checkpoint status](docs/models.md) · [Data provenance](docs/data.md) · [Source ledger](data/sources.json) |

**Release status.** The teaching materials, synthetic examples, evaluation code and recorded replies are public. The four 90M research checkpoints, their learned tokenizer and the classroom model are public on Hugging Face. The [model card](docs/models.md) lists the exact files, checksums and verification steps. The historical corpora remain with their publishers.

## Repository map

| Path | What is there |
|---|---|
| [src/dhad90/decoder.py](src/dhad90/decoder.py) | The 20-layer decoder in plain PyTorch, checked against Transformers |
| [src/dhad90/lab.py](src/dhad90/lab.py) | The CPU lab: fit a tokenizer, pretrain and tune the classroom model |
| [src/dhad90/tune.py](src/dhad90/tune.py) | The CE and Align trials, replayable on a CPU from the Chat checkpoint |
| [src/dhad90/benchmark.py](src/dhad90/benchmark.py) | The scorer for the swap test, standard library only |
| [src/dhad90/\_\_main\_\_.py](src/dhad90/__main__.py) | The `ask`, `complete` and `evaluate` commands |
| [data/](data/README.md) | Training and test scenarios, recorded replies, the loss trace and the source ledger |
| [docs/](docs) | Architecture, CPU tutorial, tuning exercise, experiments, data and rights, model card |
| [configs/](configs) | Model configuration, chat template and checkpoint digests |
| [tests/](tests) | CPU tests, including checks that the generator never receives the answer key |

## Reuse and contribute

[Apache 2.0](LICENSE) covers the original code. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) covers original documentation, diagrams and examples. Third-party material retains its own terms. The classroom weights and tokenizer use Apache 2.0. The four 90M checkpoints and their learned tokenizer use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for research and teaching. See [NOTICE](NOTICE) for attribution.

A useful first contribution is a new Arabic passage that exposes a failure while changing just one detail. [See how to propose and test one.](CONTRIBUTING.md)

To cite the project:

```bibtex
@misc{malakah2026,
  title        = {Malakah: build a small Arabic language model and test what it learned},
  author       = {h9-tec},
  year         = {2026},
  howpublished = {\url{https://github.com/h9-tec/malakah}}
}
```
