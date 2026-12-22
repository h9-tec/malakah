"""Repeat the one-attribute tuning trial locally on the Dhad Chat checkpoint."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .__main__ import load
from .benchmark import read_rows
from .lab import example

CHAT_SHA = "6c7921bdcd604eb9ab3218196d0f27c38b2e682c6eb14436bdb159f2a286c1d5"
BATCHES_SHA = "1b907dc249910cd815698c01b21bf90e61326d63c88039c8320fb47f33c79249"
STEPS = 320
PEAK = 1.8e-4


def encode(tok, row):
    """Locate the answer in the passage for the optional attention loss."""
    ids, cut = example(tok, row["question"], row["answer"])
    answer = ids[cut:-1]
    hits = [
        i for i in range(cut - len(answer) + 1) if ids[i : i + len(answer)] == answer
    ]
    if len(hits) != 1:
        raise ValueError(f"Need exactly one answer span in {row['id']}")
    return ids, cut, hits[0]


def schedule(tok, path):
    rows = [encode(tok, row) for row in read_rows(path)]
    batches = [rows[i : i + 8] for i in range(0, len(rows), 8)]
    digest = hashlib.sha256(json.dumps(batches).encode()).hexdigest()
    if digest != BATCHES_SHA:
        raise ValueError(
            "Check the original training order, Chat template and tokenizer"
        )
    return batches


def projections(net):
    """Freeze the network except the queries and keys of layers 6 through 19."""
    net.eval().requires_grad_(False)
    net.set_attn_implementation("eager")
    for layer in net.model.layers[6:]:
        layer.self_attn.q_proj.requires_grad_(True)
        layer.self_attn.k_proj.requires_grad_(True)
    return [p for p in net.parameters() if p.requires_grad]


def forward(net, batch):
    # Right padding is invisible to every position used by the causal losses.
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x[:-1]) for x, _, _ in batch], batch_first=True
    )
    out = net.model(input_ids=ids, use_cache=False, output_attentions=True)
    samples = torch.arange(len(batch))
    ends = [cut - 1 for _, cut, _ in batch]
    starts = [start for _, _, start in batch]
    mass = torch.stack([a[samples, :, ends, starts] for a in out.attentions[-4:]])
    return out.last_hidden_state, mass


def objectives(net, batch, heads):
    hidden, mass = forward(net, batch)
    # Predict the first answer token from the last prompt position, through EOS.
    states = [hidden[i, cut - 1 : len(x) - 1] for i, (x, cut, _) in enumerate(batch)]
    labels = torch.tensor([y for x, cut, _ in batch for y in x[cut:]])
    ce = F.cross_entropy(net.lm_head(torch.cat(states)), labels)
    selected = mass[torch.arange(len(heads)), :, heads]
    return ce, -selected.clamp_min(1e-30).log().mean()


def rate(step):
    progress = (max(10, step) - 10) / (STEPS - 10)
    return PEAK * min(1, step / 10) * (0.55 + 0.45 * math.cos(math.pi * progress))


def train(net, batches, arm, steps):
    params = projections(net)
    with torch.no_grad():
        _, mass = forward(net, batches[0] + batches[1])
        heads = mass.mean(1).argmax(-1)
    opt = torch.optim.AdamW(params, lr=PEAK, betas=(0.9, 0.95), weight_decay=0.01)
    history = []
    for step, batch in enumerate(batches[:steps], 1):
        opt.param_groups[0]["lr"] = rate(step)
        opt.zero_grad(set_to_none=True)
        ce, alignment = objectives(net, batch, heads)
        loss = ce + 0.35 * alignment if arm == "align" else ce
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        row = {
            "step": step,
            "ce": ce.item(),
            "alignment": alignment.item(),
            "norm": norm.item(),
        }
        history.append(row)
        if step == 1 or step % 32 == 0:
            print(arm, row, flush=True)
    return {"arm": arm, "heads": heads.tolist(), "history": history}


def run(chat: Path, data: Path, arm: str, output: Path | None):
    if output is not None and output.exists():
        raise FileExistsError(
            f"Choose a new output directory. Already exists at {output}"
        )
    digest = hashlib.sha256()
    with (chat / "model.safetensors").open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != CHAT_SHA:
        raise ValueError("This experiment starts from the original Dhad 90M Chat model")
    tok, net = load(chat)
    if net.dtype != torch.float32 or len(net.model.layers) != 20:
        raise ValueError("Expected 20 layers in FP32")
    batches = schedule(tok, data)
    report = train(net, batches, arm, 1 if output is None else STEPS)
    print("Selected heads", report["heads"])
    if output is not None:
        output.mkdir(parents=True)
        net.save_pretrained(output)
        tok.save_pretrained(output)
        (output / "run.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("arm", choices=("ce", "align"))
    parser.add_argument("--data", type=Path, default=Path("data/train.jsonl"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Save all weights in a new directory")
    mode.add_argument(
        "--smoke", action="store_true", help="Run one step without saving"
    )
    args = parser.parse_args()
    try:
        run(args.chat, args.data, args.arm, args.output)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
