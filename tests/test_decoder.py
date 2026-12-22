"""Check the teaching decoder against an independent Transformers implementation."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
Dhad90 = pytest.importorskip("dhad90.decoder").Dhad90

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "dhad-90m.json"


@pytest.fixture
def tiny():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config.update(
        vocab_size=64,
        num_hidden_layers=2,
        hidden_size=48,
        intermediate_size=128,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=16,
        torch_dtype="float32",
    )
    return config


def test_90m_parameter_count_without_allocating_weights():
    with torch.device("meta"):
        model = Dhad90.from_json(CONFIG)
    assert sum(p.numel() for p in model.parameters()) == 89_234_496
    assert model.layers[0].qkv.shape == (960, 576)
    assert model.layers[0].up.shape == (3072, 576)
    assert model.co.shape == (2048, 64)
    assert model.co.is_meta


def test_logits_and_embedding_gradient_match_transformers(tiny):
    hf = pytest.importorskip("transformers")
    model = Dhad90(tiny)
    # The scratch trainer treats token 0 as ordinary input EOS. Without this
    # override nn.Embedding drops the input gradient at the export's pad ID.
    tiny["pad_token_id"] = None
    reference = hf.LlamaForCausalLM(hf.LlamaConfig(**tiny))
    reference.load_state_dict(model.hf_state(), strict=True)
    ids = torch.tensor([[1, 13, 9, 0], [4, 17, 2, 8]])
    actual = model(ids)
    expected = reference(input_ids=ids, use_cache=False).logits
    assert actual.shape == (2, 4, 64)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(
        model.embed.grad, reference.model.embed_tokens.weight.grad, atol=1e-5, rtol=1e-4
    )


def test_export_pad_id_keeps_logits_but_suppresses_eos_input_gradient(tiny):
    hf = pytest.importorskip("transformers")
    model = Dhad90(tiny)
    reference = hf.LlamaForCausalLM(hf.LlamaConfig(**tiny))
    reference.load_state_dict(model.hf_state(), strict=True)
    ids = torch.tensor([[2, 0, 5]])
    actual = model(ids)
    expected = reference(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    # Only score token 5, so there is no output-side contribution to row 0.
    actual[..., 5].sum().backward()
    expected[..., 5].sum().backward()
    assert model.embed.grad[0].abs().sum() > 0
    assert reference.model.embed_tokens.weight.grad[0].abs().sum() == 0


def test_future_tokens_cannot_change_the_prefix(tiny):
    model = Dhad90(tiny)
    ids = torch.tensor([[1, 13, 9, 0], [1, 13, 2, 8]])
    logits = model(ids)
    torch.testing.assert_close(logits[0, :2], logits[1, :2])
    assert not torch.allclose(logits[0, 2:], logits[1, 2:])
    with pytest.raises(ValueError, match="time"):
        model(torch.ones(1, 17, dtype=torch.long))


def test_invalid_head_grouping(tiny):
    with pytest.raises(ValueError, match="divisible"):
        Dhad90({**tiny, "num_key_value_heads": 4})
