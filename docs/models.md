# Dhad 90M model card

**Intended use** · Study Arabic tokenization, next-token prediction, instruction tuning and fact assignment. All four research models are experimental. They can invent answers, mix up people, repeat passages and stop too early. They should not be used for decisions about people or as reliable sources of facts.

## What is available

The [classroom lab](build.md) builds an independent 246,240-parameter model entirely from the published examples. The [archived evaluation](experiments.md) lets anyone check the research results without a model download.

For a ready-made exercise, download the [classroom checkpoint](https://huggingface.co/HeshamHaroon/dhad-classroom) from Hugging Face. Its `model.safetensors` has SHA-256 `5ba9c87aab6c000672248cf52badbef8fcd8aa2d15db5423bd3df92a6efae97b`. It uses Apache 2.0. Rebuilding the lab twice on our CPU gave identical tokenizer and weight files. The tiny model scored 0/256 on each panel.

The four **90M** checkpoints below are public on Hugging Face, in [one collection](https://huggingface.co/collections/HeshamHaroon/malakah-dhad-90m-6b2a6ada5e9fcb5fd8b2b1ce). The weights and the fitted tokenizer use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for research and teaching. [The data guide](data.md) explains the conflicting Shamela terms, the missing revisions and the inherited teacher examples. Those questions stay open, and each source keeps its own terms. Training on public text carries risks of memorization and disclosure. The checks below cover file identity and experiment reproduction. They do not rule out memorization.

| Repository | Starting point | Task | Storage |
|---|---|---|---|
| [dhad-90m-base](https://huggingface.co/HeshamHaroon/dhad-90m-base) | Random weights | Predict the next token, historical run D at step 45,777 | BF16 |
| [dhad-90m-chat](https://huggingface.co/HeshamHaroon/dhad-90m-chat) | Base | Answer prompts after four epochs of supervised tuning | BF16 |
| [dhad-90m-ce](https://huggingface.co/HeshamHaroon/dhad-90m-ce) | Chat | Answer one-attribute questions with standard cross-entropy | FP32 |
| [dhad-90m-align](https://huggingface.co/HeshamHaroon/dhad-90m-align) | Chat | Same questions with an additional attention loss | FP32 |

Each repository holds a **complete** [89,234,496-parameter decoder](architecture.md), its configuration and the same 32K tokenizer. CE and Align each replace 28 query and key tensors in a full-precision copy of Chat. Both are standalone models. Neither passed our criteria for moving to a second attribute. The original base remains the reference.

[SHA-256 digests](../configs/checkpoints.json) identify the exact files. The `model_sha256` field of each entry is the digest of `model.safetensors` in the matching repository. The archive fields describe ZIP packages built from the same folders. The tokenizer JSON has SHA-256 `30e90eaf3ddd7d03a7471ea26449ecb7c0233df0036ec45b8f17f6669bd34e6e`. Changing the tokenizer changes which embedding each input selects.

## Verify a download

The `hf` command comes with `huggingface_hub`. Download one checkpoint into `build/` and compare its weights with the version-controlled digest. Change `name` for the other variants.

```bash
python -m pip install -U huggingface_hub
hf download HeshamHaroon/dhad-90m-chat --local-dir build/dhad-90m-chat
python - <<'EOF'
from pathlib import Path
import hashlib, json

name = "dhad-90m-chat"
index = json.loads(Path("configs/checkpoints.json").read_text())
expected = index[name + ".zip"]["model_sha256"]

digest = hashlib.sha256()
with (Path("build") / name / "model.safetensors").open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        digest.update(chunk)
if digest.hexdigest() != expected:
    raise SystemExit("Weights checksum differs")
print("Weights match", name)
EOF
```

## Generate locally

Install the [lab dependencies](build.md). Give Base a text prefix with `complete`. The other three models use `ask`, which formats one Arabic user turn. Both commands use local Safetensors files, CPU FP32 and greedy decoding. They never look up the reference answer or call an external service.

```bash
python -m dhad90 complete build/dhad-90m-base 'في صباح يوم الجمعة' --max-new-tokens 32
python -m dhad90 ask build/dhad-90m-chat 'ماذا يحدث للماء حين يغلي؟'
python -m dhad90 ask build/dhad-90m-ce 'أضافت دعاء إلى الشاي بعض النعناع وأما ريم فأضافت إليه بعض الهيل.
ماذا أضافت دعاء إلى الشاي؟ أجب بكلمة واحدة.' --max-new-tokens 16
```

## Compare with the archive

```bash
python -m dhad90 evaluate build/dhad-90m-ce --label ce --output build/ce-replies.jsonl
python -m dhad90.benchmark --replies build/ce-replies.jsonl --show n27
```

Each question runs in a new context. The generator receives only the question string and has a budget of 16 tokens including EOS. The grader reads the labels separately. We verified all 512 generations per model for Chat, CE and Align against [the saved replies](../data/replies.jsonl). The text, stop flags and token counts matched on our CPU. Other library versions or hardware may change near-tied choices. Base was checked for raw text generation only.

To repeat the update itself from Chat, follow the [tuning exercise](tune.md). For a completely public exercise, run the same evaluation commands on `build/tiny` with `--label tiny` and a new output file.
