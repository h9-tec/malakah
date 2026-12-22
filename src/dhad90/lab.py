"""Build a miniature Arabic decoder from scratch on CPU, with no model downloads."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

EOS = "<|endoftext|>"
CONTEXT = 256
IGNORE = -100
BATCH_SIZE = 4
Row = tuple[list[int], int]
TEMPLATE = (
    "{% for m in messages %}{% if m.role == 'user' %}"
    "{{ 'السؤال: ' + m.content + '\\nالجواب:' }}"
    "{% elif m.role == 'assistant' %}{{ ' ' + m.content.strip() + '\\n' }}"
    "{% else %}{{ raise_exception('Expected a user or assistant message') }}"
    "{% endif %}{% endfor %}"
)


def train_tokenizer(documents: list[str]) -> PreTrainedTokenizerFast:
    """All 256 bytes are available before learning frequent byte pairs."""
    core = Tokenizer(models.BPE())
    core.normalizer = normalizers.NFC()
    core.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ]
    )
    core.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[EOS],
        show_progress=False,
    )
    core.train_from_iterator(documents, trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=core,
        model_max_length=CONTEXT,
        eos_token=EOS,
        pad_token=EOS,
        chat_template=TEMPLATE,
        clean_up_tokenization_spaces=False,
    )


def new_model(vocab_size: int) -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=96,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=CONTEXT,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
        bos_token_id=None,
        pad_token_id=0,
        eos_token_id=0,
    )
    return LlamaForCausalLM(config)


def example(tok: PreTrainedTokenizerFast, text: str, answer: str | None = None) -> Row:
    """Return token IDs and the first supervised position, before the causal shift."""
    if not isinstance(text, str) or not text.strip() or EOS in text:
        raise ValueError("Expected nonempty text without the reserved EOS marker")
    if answer is None:
        ids = tok.encode(text, add_special_tokens=False)
        cut = 0
    else:
        if not isinstance(answer, str) or not answer.strip() or EOS in answer:
            raise ValueError(
                "Expected a nonempty answer without the reserved EOS marker"
            )
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok.encode(prompt, add_special_tokens=False)
        cut = len(ids)
        ids.extend(tok.encode(" " + answer.strip(), add_special_tokens=False))
    ids.append(tok.eos_token_id)
    if len(ids) > CONTEXT:
        raise ValueError(
            f"Example exceeds {CONTEXT} tokens. Split or shorten the input."
        )
    return ids, cut


def collate(rows: list[Row]) -> dict[str, torch.Tensor]:
    """Distinguish padding from a real end marker even though both have ID zero."""
    width = max(len(ids) for ids, _ in rows)
    inputs = torch.zeros((len(rows), width), dtype=torch.long)
    mask = torch.zeros_like(inputs)
    labels = torch.full_like(inputs, IGNORE)
    for i, (ids, cut) in enumerate(rows):
        inputs[i, : len(ids)] = torch.tensor(ids)
        mask[i, : len(ids)] = 1
        labels[i, cut : len(ids)] = inputs[i, cut : len(ids)]
    return {"input_ids": inputs, "attention_mask": mask, "labels": labels}


def optimize(
    model: LlamaForCausalLM, rows: list[Row], rng: random.Random, steps: int, lr: float
) -> dict:
    """Use a fresh optimizer for each stage. Transformers shifts the labels once."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    targets = 0
    for _ in range(steps):
        batch = collate(rng.choices(rows, k=BATCH_SIZE))
        targets += (batch["labels"][:, 1:] != IGNORE).sum().item()
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    return {
        "steps": steps,
        "lr": lr,
        "rows": len(rows),
        "targets": targets,
        "loss": losses,
    }


def read_lines(path: Path) -> tuple[list[str], str]:
    raw = path.read_bytes()
    lines = [line for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"No documents in {path}")
    return lines, hashlib.sha256(raw).hexdigest()


def build(
    output: Path,
    corpus: Path,
    instructions: Path,
    seed: int,
    pretrain_steps: int,
    sft_steps: int,
) -> dict:
    if output.exists():
        raise FileExistsError(
            f"Choose a new output directory. Already exists: {output}"
        )
    if pretrain_steps < 1 or sft_steps < 0:
        raise ValueError("Use at least one pretraining step and zero or more SFT steps")
    documents, digest = read_lines(corpus)
    tok = train_tokenizer(documents)
    pretrain = [example(tok, doc) for doc in documents]
    supervised = []
    if sft_steps:
        lines, sft_digest = read_lines(instructions)
        for i, line in enumerate(lines, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"Expected an object in instruction {i}")
            if row.get("answer") is None:
                raise ValueError(f"Expected a text answer in instruction {i}")
            if not isinstance(row["answer"], str):
                raise TypeError(f"Expected a text answer in instruction {i}")
            supervised.append(example(tok, row["question"], row["answer"]))

    rng = random.Random(seed)
    torch.random.default_generator.manual_seed(seed)
    with torch.device("cpu"):
        model = new_model(len(tok))
        report = {
            "seed": seed,
            "batch_size": BATCH_SIZE,
            "parameters": sum(p.numel() for p in model.parameters()),
            "vocab_size": len(tok),
            "corpus_sha256": digest,
            "pretrain": optimize(model, pretrain, rng, pretrain_steps, 0.002),
        }
        if supervised:
            report["instructions_sha256"] = sft_digest
            report["sft"] = optimize(model, supervised, rng, sft_steps, 0.001)

    output.mkdir(parents=True, exist_ok=False)
    model.eval().save_pretrained(output)
    tok.save_pretrained(output)
    (output / "run.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path("examples/corpus.txt"))
    parser.add_argument("--instructions", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--pretrain-steps", type=int, default=60)
    parser.add_argument(
        "--sft-steps", type=int, default=40, help="Set to zero for a base model"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        report = build(**vars(args))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Saved {report['parameters']:,} parameters to {args.output}")
    for stage in ("pretrain", "sft"):
        if stage in report:
            losses = report[stage]["loss"]
            print(
                f"{stage} | {len(losses)} updates | mean loss {sum(losses) / len(losses):.3f}"
            )


if __name__ == "__main__":
    main()
