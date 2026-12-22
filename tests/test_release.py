"""Check the release metadata and keep answer keys out of prompt construction."""

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dhad90 import __main__ as cli

ROOT = Path(__file__).resolve().parents[1]


def test_published_inputs_match_ledger():
    data = ROOT / "data"
    ledger = json.loads((data / "sources.json").read_text(encoding="utf-8"))
    hashes = ledger["one90"]["published_jsonl_sha256"]
    assert set(hashes) == {
        f"{k}.jsonl" for k in ("train", "fresh", "matched", "replies")
    }
    for filename, sha in hashes.items():
        assert hashlib.sha256((data / filename).read_bytes()).hexdigest() == sha
    with (data / "pretraining.csv").open(encoding="utf-8") as stream:
        milestones = list(csv.DictReader(stream))
    assert len(milestones) == 12
    assert int(milestones[-1]["tokens"]) == 3_000_041_472
    for row in milestones:
        assert int(row["step"]) * 32 * 2048 == int(row["tokens"])


def test_raw_prompt_and_missing_templates():
    tok = SimpleNamespace(chat_template=None)
    assert cli.render(tok, "بيروت ", False) == "بيروت "
    with pytest.raises(ValueError, match="no chat template"):
        cli.render(tok, "بيروت", True)
    with pytest.raises(ValueError, match="nonempty"):
        cli.render(tok, " ", False)


def test_eval_never_prompts_with_the_label(tmp_path, monkeypatch):
    seen = []
    for name in ("fresh", "matched"):
        item = {"id": name, "question": "أين؟", "answer": "secret", "other": "rival"}
        (tmp_path / f"{name}.jsonl").write_text(
            json.dumps(item) + "\n", encoding="utf-8"
        )

    def generate(tok, net, prompts, limit):
        seen.extend(prompts)
        assert limit == 16
        return [{"text": "", "tokens": 0, "stopped": True}]

    def template(messages, **kwargs):
        assert messages == [{"role": "user", "content": "أين؟"}]
        return messages[0]["content"]

    tok = SimpleNamespace(chat_template=True, apply_chat_template=template)
    monkeypatch.setattr(cli, "generate", generate)
    output = tmp_path / "replies.jsonl"
    cli.evaluate(tok, None, tmp_path, output, "demo")
    assert seen == ["أين؟", "أين؟"]
    assert "secret" not in output.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        cli.evaluate(tok, None, tmp_path, output, "demo")


def test_greedy_suffix_and_eos(tmp_path):
    torch = pytest.importorskip("torch")
    lab = pytest.importorskip("dhad90.lab")
    tok = lab.train_tokenizer(["أين المسجد؟", "هو في الحي."])
    assert tok.chat_template == (ROOT / "configs/chat_template.jinja").read_text(
        encoding="utf-8"
    )
    net = lab.new_model(len(tok))
    net.save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    loaded, model = cli.load(tmp_path)
    assert model.device.type == "cpu" and not model.training
    with pytest.raises(ValueError, match="context window"):
        cli.generate(loaded, model, ["أين؟"], 257)
    with torch.no_grad():
        model.get_input_embeddings().weight.zero_()
    # Every score ties at zero. Greedy decoding returns token 0, which is EOS.
    assert cli.generate(loaded, model, ["أين؟", "أين المسجد؟"], 2) == [
        {"text": "", "stopped": True, "tokens": 0},
        {"text": "", "stopped": True, "tokens": 0},
    ]
