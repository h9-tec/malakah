"""CPU examples use synthetic fixtures and never fetch an existing model."""

import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
lab = pytest.importorskip("dhad90.lab")


@pytest.fixture(scope="module")
def tok():
    return lab.train_tokenizer(["في البيت زهرة.", "في الحديقة شجرة."])


def test_round_trip_and_arabic_template(tok):
    text = "أين الزهرة؟ ٣٨ + 12 🌻"
    ids = tok.encode(text, add_special_tokens=False)
    assert tok.decode(ids) == text
    assert tok.pad_token_id == tok.eos_token_id == 0
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    assert prompt == f"السؤال: {text}\nالجواب:"


def test_supervision_masks_prompt_and_pad_but_keeps_end_marker(tok):
    source = lab.example(tok, "في البيت زهرة.")
    question = "يسكن فريد في مسقط. أين يسكن فريد؟"
    ids, cut = lab.example(tok, question, "مسقط")
    assert tok.decode(ids[:cut]) == f"السؤال: {question}\nالجواب:"
    assert tok.decode(ids[cut:-1]) == " مسقط"
    batch = lab.collate([source, (ids, cut)])
    labels = batch["labels"]
    n = len(source[0])
    assert labels[0, :n].tolist() == source[0]
    assert labels[0, n - 1] == labels[1, -1] == tok.eos_token_id
    assert batch["attention_mask"][0, n - 1] == 1
    assert batch["attention_mask"][0, n:].sum() == 0
    assert (labels[0, n:] == -100).all()
    assert (labels[1, :cut] == -100).all()
    assert labels[1, cut:].tolist() == ids[cut:]


def test_reject_injected_eos_and_overlong_documents(tok):
    with pytest.raises(ValueError, match="reserved EOS"):
        lab.example(tok, "سؤال", lab.EOS)
    with pytest.raises(ValueError, match="exceeds"):
        lab.example(tok, "أين " * lab.CONTEXT)


def test_build_and_reload(tmp_path: Path):
    corpus = tmp_path / "text.txt"
    instructions = tmp_path / "examples.jsonl"
    output = tmp_path / "tiny"
    corpus.write_text("قارب صغير.\nبحر واسع.\n", encoding="utf-8")
    instructions.write_text(
        json.dumps({"question": "ماذا رسم فريد؟", "answer": "قاربا"}), encoding="utf-8"
    )
    args = (output, corpus, instructions, 731, 2, 1)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        report = lab.build(*args)
        assert (output / "model.safetensors").is_file()
        assert report == json.loads((output / "run.json").read_text(encoding="utf-8"))
        for stage in ("pretrain", "sft"):
            assert report[stage]["targets"] > 0
            assert all(math.isfinite(loss) for loss in report[stage]["loss"])
        model = transformers.AutoModelForCausalLM.from_pretrained(
            output, local_files_only=True, use_safetensors=True
        )
        tok = transformers.AutoTokenizer.from_pretrained(output, local_files_only=True)
        assert tok.chat_template == lab.TEMPLATE
        assert model.config.vocab_size == len(tok)
        assert (
            model.get_input_embeddings().weight is model.get_output_embeddings().weight
        )
        batch = lab.collate([lab.example(tok, "قارب صغير.")])
        assert torch.isfinite(model(**batch).loss)
        with pytest.raises(FileExistsError):
            lab.build(*args)
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize(
    ("row", "error", "message"),
    [
        ({"question": "أين؟", "answer": None}, ValueError, "text answer"),
        ({"question": "أين؟"}, ValueError, "text answer"),
        ({"question": "أين؟", "answer": 7}, TypeError, "text answer"),
        ([], TypeError, "object"),
    ],
)
def test_invalid_instruction_cannot_become_a_pretraining_document(
    tmp_path, row, error, message
):
    corpus = tmp_path / "text.txt"
    instructions = tmp_path / "examples.jsonl"
    corpus.write_text("بحر واسع.", encoding="utf-8")
    instructions.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(error, match=message):
        lab.build(tmp_path / "tiny", corpus, instructions, 731, 1, 1)
    assert not (tmp_path / "tiny").exists()
