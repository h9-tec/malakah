# Dhad 90M model card

**Intended use** · Study Arabic tokenization, next-token prediction, instruction tuning and fact assignment. All four research models are experimental. They can invent answers, mix up people, repeat passages and stop too early. They should not be used for decisions about people or as reliable sources of facts.

## What is available

The [classroom lab](build.md) builds an independent 246,240-parameter model entirely from the published examples. The [archived evaluation](experiments.md) lets anyone check the research results without a model download.

For a ready-made exercise, [download the classroom checkpoint and checksum](https://github.com/h9-tec/malakah/releases/tag/v0.1.0). Its ZIP has SHA-256 `4e659a6b9249c1ff2e5cbd0e9cb99ef6a938d8d9502fa57ce8619d5b99dbc6b4`. Rebuilding the lab twice on our CPU gave identical tokenizer and weight files. The tiny model scored 0/256 on each panel.

The four **90M** archives below are reserved for review. Public download is pending. [The data guide](data.md) explains the conflicting Shamela terms, the missing revisions and the inherited teacher examples. There is no separate license grant here for research weights or fitted tokenizers. Training on public text carries risks of memorization and disclosure. The checks below cover file identity and experiment reproduction. They do not establish permission to distribute or rule out memorization.

| Archive | Starting point | Task | Storage |
|---|---|---|---|
| `dhad-90m-base.zip` | Random weights | Predict the next token, historical run D at step 45,777 | BF16 |
| `dhad-90m-chat.zip` | Base | Answer prompts after four epochs of supervised tuning | BF16 |
| `dhad-90m-ce.zip` | Chat | Answer one-attribute questions with standard cross-entropy | FP32 |
| `dhad-90m-align.zip` | Chat | Same questions with an additional attention loss | FP32 |

Each archive holds a **complete** [89,234,496-parameter decoder](architecture.md), its configuration and the same 32K tokenizer. CE and Align each replace 28 query and key tensors in a full-precision copy of Chat. Both are standalone models. Neither passed our criteria for moving to a second attribute. The original base remains the reference.

[Archive sizes and SHA-256 digests](../configs/checkpoints.json) identify the exact files. The tokenizer JSON has SHA-256 `30e90eaf3ddd7d03a7471ea26449ecb7c0233df0036ec45b8f17f6669bd34e6e`. Changing the tokenizer changes which embedding each input selects.

## Verify a local copy

These instructions apply if you have an archive. Place it in the repository root and use a fresh extraction directory. The example checks one ZIP against the version-controlled manifest. Change `name` for the other variants.

```bash
python - <<'PY'
from pathlib import Path
import hashlib, json, zipfile

name = "dhad-90m-chat"
archive = Path(name + ".zip")
index = json.loads(Path("configs/checkpoints.json").read_text())
expected = index[archive.name]

def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

if sha(archive) != expected["archive_sha256"]:
    raise SystemExit("Archive checksum differs")
target = Path("build") / name
target.mkdir(parents=True, exist_ok=False)
with zipfile.ZipFile(archive) as z:
    z.extractall(target.parent)
if sha(target / "model.safetensors") != expected["model_sha256"]:
    raise SystemExit("Weights checksum differs")
print(target)
PY
```

If all four ZIPs and `SHA256SUMS` are together, `sha256sum -c SHA256SUMS` checks the whole set on Linux. Each ZIP also contains a per-file `manifest.json`.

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
