"""Check the training mechanics with a miniature network built offline."""

import pytest

torch = pytest.importorskip("torch")
hf = pytest.importorskip("transformers")
tune = pytest.importorskip("dhad90.tune")
lab = pytest.importorskip("dhad90.lab")


def test_span_and_ambiguity():
    row = {
        "id": "test",
        "question": "يسكن أمين في مسقط. أين يسكن أمين؟",
        "answer": "مسقط",
    }
    tok = lab.train_tokenizer([row["question"]])
    ids, cut, start = tune.encode(tok, row)
    assert tok.decode(ids[start : start + len(ids) - cut - 1]) == " مسقط"
    assert ids[-1] == tok.eos_token_id
    with pytest.raises(ValueError, match="one answer span"):
        tune.encode(tok, dict(row, answer="أمين"))


def test_schedule_and_existing_directory(tmp_path):
    assert tune.rate(1) == pytest.approx(1.8e-5)
    assert tune.rate(10) == pytest.approx(1.8e-4)
    assert tune.rate(320) == pytest.approx(1.8e-5)
    with pytest.raises(FileExistsError, match="new output"):
        tune.run(tmp_path, tmp_path / "data.jsonl", "ce", tmp_path)


def test_tiny_training_changes_only_projections():
    config = hf.LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        eos_token_id=0,
        pad_token_id=0,
    )
    batch = [([8, 5, 6, 7, 5, 0], 4, 1), ([9, 6, 5, 6, 0], 3, 1)]
    original_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(731)
        net = hf.LlamaForCausalLM(config)
        original = {k: p.detach().clone() for k, p in net.named_parameters()}
        reports = []
        for arm in ("ce", "align"):
            net.load_state_dict(original)
            report = tune.train(net, [batch, batch], arm, 1)
            reports.append(report)
            assert len(report["heads"]) == 4
            changed = {
                k for k, p in net.named_parameters() if not torch.equal(p, original[k])
            }
            assert changed == {
                f"model.layers.{i}.self_attn.{proj}_proj.weight"
                for i in (6, 7)
                for proj in ("q", "k")
            }
        ce, align = [r["history"][0] for r in reports]
        assert ce["ce"] == align["ce"] > 0
        assert ce["alignment"] == align["alignment"] > 0
        assert ce["norm"] != align["norm"]
    finally:
        torch.set_num_threads(original_threads)
