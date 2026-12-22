"""Run a local Dhad checkpoint. No downloads, retrieval, sampling or scripted replies."""

import argparse
import json
import re
from pathlib import Path

from .benchmark import LIMIT, read_rows


def load(folder: Path):
    if not folder.is_dir():
        raise ValueError(f"Expected a local model directory at {folder}")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(3)
    common = {"local_files_only": True, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(folder, padding_side="left", **common)
    net = AutoModelForCausalLM.from_pretrained(
        folder, dtype=torch.float32, use_safetensors=True, **common
    ).eval()
    if tok.eos_token_id is None or tok.eos_token_id != net.config.eos_token_id:
        raise ValueError("Missing or inconsistent end token")
    if tok.pad_token_id is None or net.device.type != "cpu":
        raise ValueError("Expected CPU weights and a configured pad token")
    return tok, net


def render(tok, text: str, chat: bool) -> str:
    if not text.strip():
        raise ValueError("Supply a nonempty prompt")
    if not chat:
        return text
    if not tok.chat_template:
        raise ValueError(
            "This checkpoint has no chat template. Use complete for base weights."
        )
    return tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )


def generate(tok, net, prompts: list[str], limit: int) -> list[dict]:
    """Decode only the generated suffix. Count tokens before the first EOS."""
    import torch
    from transformers import GenerationConfig

    batch = tok(
        prompts,
        padding=True,
        add_special_tokens=False,
        return_attention_mask=True,
        return_token_type_ids=False,
        return_tensors="pt",
    )
    width = batch.input_ids.size(1)
    if limit < 1 or width + limit > net.config.max_position_embeddings:
        raise ValueError("Requested generation must fit the remaining context window")
    eos = tok.eos_token_id
    config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        use_cache=True,
        eos_token_id=eos,
        pad_token_id=tok.pad_token_id,
        max_new_tokens=limit,
    )
    with torch.inference_mode():
        suffixes = net.generate(**batch, generation_config=config)[:, width:].tolist()
    rows = []
    for tokens in suffixes:
        stopped = eos in tokens
        if stopped:
            tokens = tokens[: tokens.index(eos)]
        text = tok.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        rows.append({"text": text, "stopped": stopped, "tokens": len(tokens)})
    return rows


def evaluate(tok, net, data: Path, output: Path, label: str) -> None:
    if not re.fullmatch(r"[\w.-]+", label):
        raise ValueError(
            "Model label may contain only word characters, dots and hyphens"
        )
    if output.exists():
        raise FileExistsError(
            f"Choose an unused output file. Already exists at {output}"
        )
    predictions = []
    for panel in ("fresh", "matched"):
        cases = read_rows(data / f"{panel}.jsonl")
        for start in range(0, len(cases), 16):
            rows = cases[start : start + 16]
            prompts = [render(tok, row["question"], True) for row in rows]
            replies = generate(tok, net, prompts, LIMIT)
            predictions.extend(
                dict(model=label, id=row["id"], **reply)
                for row, reply in zip(rows, replies, strict=True)
            )
        print(f"{panel}  {len(cases)} replies", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("ask", "complete", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("checkpoint", type=Path)
        if name == "evaluate":
            p.add_argument("--label", default="local")
            p.add_argument("--data", type=Path, default=Path("data"))
            p.add_argument("--output", type=Path, required=True)
        else:
            p.add_argument("text")
            p.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    try:
        tok, net = load(args.checkpoint)
        if args.action == "evaluate":
            evaluate(tok, net, args.data, args.output, args.label)
        else:
            prompt = render(tok, args.text, args.action == "ask")
            print(generate(tok, net, [prompt], args.max_new_tokens)[0]["text"])
    except ImportError as exc:
        parser.error(f"Install the lab dependencies with pip install '.[lab]'. {exc}")
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
