# Build a small Arabic language model on CPU

Train a tokenizer and a decoder from random initialization. Save two checkpoints so you can see what instruction tuning changes. This exercise fits on a laptop and needs no downloaded model weights. The tiny model can produce fragments, repeat itself or stop immediately.

| | CPU lab | Dhad 90M research run |
|---|---:|---:|
| Parameters | 246,240 | 89,234,496 |
| Vocabulary | 512 | 32,000 |
| Decoder layers | 2 | 20 |
| Model width | 96 | 576 |
| Query heads / key-value heads | 6 / 2 | 9 / 3 |
| Maximum sequence length | 256 | 2,048 |
| Pretraining updates | 60 | 45,777 |

The lab numbers assume the bundled text and default settings. The [training script](../src/dhad90/lab.py) contains the whole loop. Its inputs are a [40-line Arabic story](../examples/corpus.txt) and [2,560 synthetic questions and answers](../data/train.jsonl). The original educational examples are covered by the [project notice](../NOTICE).

## 1. Start from the repository root

Use Python 3.10 or newer in an isolated environment. On Linux or macOS, run the following commands. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[lab]'
```

Installation needs access to the Python packages. After that the lab runs locally. Pick a new output path for each run to protect existing checkpoints.

## 2. Train the base model

```sh
python -m dhad90.lab --output build/base --sft-steps 0
python -m dhad90 complete build/base 'في أول الصباح' --max-new-tokens 24
```

Read these three functions in [lab.py](../src/dhad90/lab.py) as you follow the run.

1. `train_tokenizer` normalizes Unicode to NFC and isolates digits. Starting with all 256 byte symbols, byte-pair encoding learns frequent adjacent pairs. The lab uses a simpler splitting rule than the [research tokenizer](architecture.md). A new vocabulary changes the meaning of token IDs, even if two vocabularies have the same size. Always keep the tokenizer together with its weights.
2. `new_model` constructs a random decoder from a configuration. The input embedding and output projection share one weight matrix. No existing language model is loaded.
3. `optimize` samples four documents per update with replacement. A nonempty line is one document, followed by an end-of-sequence token (EOS). The model predicts the next token at each position. Transformers handles the one-position shift. AdamW updates the weights after clipping the gradient norm to 1.

Inspect the tokenizer by saving this snippet as `inspect_tokens.py` in the repository root and running `python inspect_tokens.py`.

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("build/base", local_files_only=True)
text = "أين يسكن زاهر؟"
ids = tok.encode(text, add_special_tokens=False)
print(ids)
assert tok.decode(ids) == text
```

## 3. Add instruction tuning

```sh
python -m dhad90.lab --output build/tiny
python -m dhad90 ask build/tiny 'يسكن زاهر في نزوى بينما يسكن رياض في مطرح.
أين يسكن زاهر؟' --max-new-tokens 24
```

This second command sequence repeats the same pretraining with seed 731, then adds 40 supervised fine-tuning (SFT) updates. It samples 160 rows with replacement from the 2,560 training examples. Only the `question` and `answer` fields are used. At inference time, only the question goes into the chat template.

The most useful lines to inspect are in `example` and `collate`. Consider one sample in the training set.

| Segment | Text | Contributes to SFT loss? |
|---|---|---|
| User prompt | السؤال: تدرس بثينة الأحياء، وتدرس علياء الاقتصاد. ماذا تدرس بثينة؟ | No |
| Answer prefix | الجواب: | No |
| Assistant reply | الأحياء | Yes |
| Real EOS | Token 0 | Yes |
| Padding | Token 0 | No |

The model sees the question when learning the reply. The label value `-100` excludes prompt and padding positions from the loss. The attention mask hides padding. Masking every occurrence of token 0 would also erase the signal that teaches the model to stop. [The tests](../tests/test_lab.py) check this distinction.

Each output directory includes `model.safetensors`, the tokenizer, the chat template, configuration files and `run.json`. The report records the seed, input hashes, target counts and loss at each step. Reruns on our CPU with the same dependencies produced identical weight and tokenizer hashes. Library and hardware changes can affect results.

## 4. Measure the failure

```sh
python -m dhad90 evaluate build/tiny --label tiny --output build/tiny.jsonl
python -m dhad90.benchmark --replies build/tiny.jsonl --show n03
```

Our default run completed the morning prompt with **من** and stopped. The tuned model replied **ال** to the question about زاهر. It scored **0/256** on each question set. The run demonstrates training, export and evaluation, with no expectation of fluency after 100 updates. Average training loss alone cannot tell you whether a model follows questions about unfamiliar people.

Try changing one thing at a time. A run with `--pretrain-steps 200 --sft-steps 0` lowered our mean pretraining loss from 5.11 to 3.20. On the same morning prompt it repeated fragments until it reached the 24-token limit.

To use your own material, pass `--corpus path/to/text.txt` and `--instructions path/to/training.jsonl`. Both files must be UTF-8. Write one document per line and one JSON object with nonempty question and answer strings per instruction line. Shorten examples that exceed 256 tokens. Keep validation documents, names and test questions separate before you train the tokenizer.

## 5. Plan a larger run

First verify the [90M configuration](../configs/dhad-90m.json) without allocating weight storage. PyTorch's meta device tracks tensor dimensions. This is a parameter count check and does not train a model.

```python
import torch
from transformers import LlamaConfig, LlamaForCausalLM

config = LlamaConfig.from_json_file("configs/dhad-90m.json")
with torch.device("meta"):
    model = LlamaForCausalLM(config)
assert sum(p.numel() for p in model.parameters()) == 89_234_496
assert model.lm_head.weight is model.model.embed_tokens.weight
```

The research run required additional data and a different training pipeline. Use these checkpoints to design your own experiment.

| Stage | Dhad's research recipe | What to verify |
|---|---|---|
| Build the corpus | Collect and deduplicate Arabic documents. Reserve validation text and screen evaluation overlap. | Record [source terms](data.md), revision hashes, filtering decisions and per-source counts. |
| Pack the tokens | Train the 32K tokenizer and freeze it. Separate documents with EOS and stream packed sequences from 12 shards. | Check round trips, token ranges and shard hashes. Test recovery from an interrupted run. |
| Pretrain | Seed 731, 32 sequences × 2,048 targets × 45,777 updates = 3,000,041,472 targets. AdamW peaked at 0.0003 after 2% warmup, followed by cosine decay. | Run a small budget first. Compare validation loss at each shard boundary and retain the best checkpoint separately from the last one. |
| Tune Chat | Four epochs of 45,663 examples. Seed 30977, 2,656 updates, peak learning rate 0.00016. Mask earlier turns and the current prompt. | Count real reply targets. Check new questions, stopping behavior and previous capabilities. |
| Test one change | The later one-attribute trial started from Chat and updated only attention query and key projections in layers 6–19. | Reverse person order, swap values and change who is asked about. Count scenarios with all eight replies correct. |

The lab deliberately keeps all examples in memory and starts a new optimizer per stage. Raising its step count cannot reproduce the research checkpoints. See [the experiment log](experiments.md) for changes that improved one measurement while hurting another.
