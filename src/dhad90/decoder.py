"""Dhad's decoder from pair90_train.py, with configurable dimensions.

This PyTorch implementation exposes the math behind the Transformers export.
Pass dense, unpadded token sequences. Each call recomputes the whole prefix.
The training script's fused weights and initialization order are preserved.
"""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def rotate(x: torch.Tensor) -> torch.Tensor:
    """RoPE pairs the first half of each head with the second half."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Layer(nn.Module):
    """One pre-normalized decoder block. Both residual paths preserve [B, T, C]."""

    def __init__(self, config: dict):
        super().__init__()
        width = config["hidden_size"]
        ff = config["intermediate_size"]
        self.heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.dim = config["head_dim"]
        self.eps = config["rms_norm_eps"]

        # A linear map stores [output features, input features]. One multiply
        # makes Q, K and V, a second fused matrix makes both SwiGLU inputs.
        kv_width = self.kv_heads * self.dim
        self.parts = (width, kv_width, kv_width)
        self.pre = nn.Parameter(torch.ones(width))
        self.post = nn.Parameter(torch.ones(width))
        self.qkv = nn.Parameter(torch.empty(sum(self.parts), width))
        self.proj = nn.Parameter(torch.empty(width, width))
        self.up = nn.Parameter(torch.empty(2 * ff, width))
        self.down = nn.Parameter(torch.empty(width, ff))

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        batch, time, width = x.shape
        a = F.rms_norm(x, (width,), self.pre, eps=self.eps)
        q, k, v = F.linear(a, self.qkv).split(self.parts, dim=-1)

        # [B, T, heads * D] -> [B, heads, T, D]. Each group of three
        # query heads in Dhad 90M reads from a single key/value head.
        q = q.view(batch, time, self.heads, self.dim).transpose(1, 2)
        k = k.view(batch, time, self.kv_heads, self.dim).transpose(1, 2)
        v = v.view(batch, time, self.kv_heads, self.dim).transpose(1, 2)
        q = q * cos + rotate(q) * sin
        k = k * cos + rotate(k) * sin
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        joined = a.transpose(1, 2).reshape(batch, time, width)
        x = x + F.linear(joined, self.proj)

        # Each token passes independently through a gated feed-forward network.
        a = F.rms_norm(x, (width,), self.post, eps=self.eps)
        gate, value = F.linear(a, self.up).chunk(2, dim=-1)
        return x + F.linear(F.silu(gate) * value, self.down)


class Dhad90(nn.Module):
    """Initialize random weights on CPU or inspect their shapes on the meta device.

    The JSON supplies architecture dimensions. Export metadata such as
    torch_dtype and use_cache has no effect on this teaching implementation.
    """

    @classmethod
    def from_json(cls, path: str | Path, seed: int = 731) -> "Dhad90":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), seed)

    def __init__(self, config: dict, seed: int = 731):
        super().__init__()
        width = config["hidden_size"]
        heads = config["num_attention_heads"]
        kv_heads = config["num_key_value_heads"]
        dim = config["head_dim"]
        length = config["max_position_embeddings"]
        if dim <= 0 or dim % 2 or width != heads * dim:
            raise ValueError(
                "Expected even head_dim and hidden_size = heads * head_dim"
            )
        if kv_heads <= 0 or heads % kv_heads:
            raise ValueError(
                "The query head count must be divisible by the KV head count"
            )
        if (
            config.get("attention_bias", False)
            or config.get("mlp_bias", False)
            or config.get("hidden_act", "silu") != "silu"
            or not config.get("tie_word_embeddings", True)
        ):
            raise ValueError("Dhad uses bias-free layers, SwiGLU and tied embeddings")

        self.eps = config["rms_norm_eps"]
        self.embed = nn.Parameter(torch.empty(config["vocab_size"], width))
        self.layers = nn.ModuleList(
            Layer(config) for _ in range(config["num_hidden_layers"])
        )
        self.final = nn.Parameter(torch.ones(width))
        rng = torch.Generator(device="cpu").manual_seed(seed)
        for p in self.parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=0.02, generator=rng)

        # Cache one [context, D] pair of rotation tables shared by all layers.
        theta = config["rope_theta"]
        freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        phase = torch.outer(torch.arange(length).float(), freq).repeat(1, 2)
        self.register_buffer("co", phase.cos(), persistent=False)
        self.register_buffer("si", phase.sin(), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Map IDs [batch, time] to next-token logits [batch, time, vocabulary]."""
        if ids.ndim != 2 or not 0 < ids.size(1) <= self.co.size(0):
            raise ValueError(
                f"Expected [batch, time] with 1 <= time <= {self.co.size(0)}"
            )
        time = ids.size(1)
        x = F.embedding(ids, self.embed)
        cos, sin = self.co[:time].to(x.dtype), self.si[:time].to(x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin)
        x = F.rms_norm(x, (x.size(-1),), self.final, eps=self.eps)
        # The same [vocabulary, width] table encodes inputs and scores outputs.
        return F.linear(x, self.embed)

    def hf_state(self) -> dict[str, torch.Tensor]:
        """Expose detached views for LlamaForCausalLM.load_state_dict()."""
        embed = self.embed.detach()
        state = {
            "model.embed_tokens.weight": embed,
            "lm_head.weight": embed,
            "model.norm.weight": self.final.detach(),
        }
        for i, layer in enumerate(self.layers):
            prefix = f"model.layers.{i}."
            state[prefix + "input_layernorm.weight"] = layer.pre.detach()
            state[prefix + "post_attention_layernorm.weight"] = layer.post.detach()
            qkv = layer.qkv.detach().split(layer.parts, dim=0)
            for name, weight in zip("qkv", qkv):
                state[prefix + f"self_attn.{name}_proj.weight"] = weight
            state[prefix + "self_attn.o_proj.weight"] = layer.proj.detach()
            gate, up = layer.up.detach().chunk(2, dim=0)
            state[prefix + "mlp.gate_proj.weight"] = gate
            state[prefix + "mlp.up_proj.weight"] = up
            state[prefix + "mlp.down_proj.weight"] = layer.down.detach()
        return state
