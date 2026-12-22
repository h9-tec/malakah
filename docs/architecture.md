# Inside Dhad 90M

Dhad is a dense, causal Transformer trained from random initialization. Every token passes through the same 20 decoder blocks. The model uses the Llama architecture for interoperability with Transformers. We initialized the weights ourselves, including the Arabic word-piece embeddings.

[Read the PyTorch decoder](../src/dhad90/decoder.py) alongside [the original configuration](../configs/dhad-90m.json). The model uses a context of 2,048 tokens, including both prompt and completion.

## Follow one token

![Inside Dhad 90M. A token passes through a 32,000 by 576 embedding, twenty identical decoder blocks, a final RMSNorm and the same embedding table again to score the next token. Each block has grouped-query attention and a SwiGLU feed-forward path. Parameters: embedding 18,432,000, attention 17,694,720, feed-forward 53,084,160, RMSNorm scales 23,616.](../assets/architecture.svg)

1. The embedding table turns each integer ID into a vector of 576 numbers.
2. Each block uses RMSNorm with epsilon `1e-5` before both attention and the feed-forward network. Each sublayer adds its result back to its input.
3. **Grouped-query attention** uses nine query heads of width 64. Groups of three share one key and one value head, giving three key/value heads. Rotary position embeddings (RoPE, base 10,000) rotate queries and keys. A causal mask prevents future tokens from affecting earlier predictions.
4. The **SwiGLU** feed-forward path projects the normalized input twice to width 1,536. It applies SiLU to the gate, multiplies by the other projection and maps the product back to 576. The projections have no bias.
5. After a final RMSNorm, the same embedding table scores every possible next token. The evaluation decoder takes the highest score, appends that token and repeats until EOS or the token limit.

## Count the parameters

| Component | Calculation | Parameters |
|---|---|---:|
| Token embedding and tied output | 32,000 × 576 | 18,432,000 |
| Attention per block | 2 × 576² + 2 × 576 × 192 | 884,736 |
| Feed-forward per block | 3 × 576 × 1,536 | 2,654,208 |
| Two RMSNorm scales per block | 2 × 576 | 1,152 |
| All 20 blocks | 20 × 3,540,096 | 70,801,920 |
| Final RMSNorm | 576 | 576 |
| **Total** | **18,432,000 + 70,801,920 + 576** | **89,234,496** |

The `90M` in the name rounds the total. The fact-assignment trials updated the query and key projections in the final 14 blocks. That gives `14 × (576 × 576 + 576 × 192) = 6,193,152` trainable parameters.

After [installing the lab](build.md), run this from the repository root. The meta device constructs the shapes without allocating the full set of weights.

```python
import torch
from dhad90.decoder import Dhad90

with torch.device("meta"):
    model = Dhad90.from_json("configs/dhad-90m.json")
print(sum(p.numel() for p in model.parameters()))
print(model.layers[0].qkv.shape)  # [960, 576]
```

The original trainer fused the three attention projections into one matrix and the two input projections of SwiGLU into another. `hf_state()` separates them for `LlamaForCausalLM`. The [equivalence tests](../tests/test_decoder.py) compare scores and gradients at small scale. One detail matters for training on packed documents. The scratch embedding gives EOS an input gradient. A Transformers embedding with `padding_idx=0` suppresses that part of the gradient, since EOS and padding share ID 0. For a dense comparison, set the reference model's `pad_token_id=None` before construction. When padding examples, mask positions using sequence lengths.

## The Arabic tokenizer

**dhad-32k** is a byte-level byte-pair encoding (BPE) tokenizer with 32,000 entries including five reserved IDs. It was trained on a separate [377,607-document sample](data.md). It normalizes Unicode to NFC. A complete alphabet of 256 byte symbols lets it encode unfamiliar strings without an unknown token.

| Stage | What happens |
|---|---|
| Prepare Arabic words | CAMeL Tools with `calima-msa-r13` and `d3tok` proposes clitic boundaries. Keep a split only if its pieces reconstruct the original word exactly. |
| Learn merges | Split at those temporary boundaries and discard the boundary markers before byte encoding. Learn frequent pairs within the resulting pieces, with minimum frequency two. This follows the idea in [MorphBPE](https://arxiv.org/abs/2502.00894). |
| Encode new text | Use a Qwen2-compatible split pattern from [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), followed by ByteLevel with `add_prefix_space=False` and `use_regex=False`. Each digit is split separately. No morphological analyzer runs at inference. |

The vocabulary and merge table were learned for Dhad. The upstream split pattern is credited to the Qwen team under [Apache 2.0](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE). The project’s [classroom tokenizer](../src/dhad90/lab.py) uses a simpler rule and a smaller vocabulary.

| Input | Actual Dhad token IDs |
|---|---|
| ضاد | `318, 340` |
| أين تسكن مريم؟ | `7134, 17275, 6121, 540` |
| عام 2026 | `637, 225, 22, 20, 22, 26` |
| وسيكتبونها | `2136, 1018, 10119` |

ID 0 is `<|endoftext|>` for EOS and padding. IDs 1–4 are `<|im_start|>`, `<|im_end|>`, `<|think|>` and `<|/think|>`. These four reserved entries are unused in the [Chat prompt format](../configs/chat_template.jinja). There is no automatic beginning token. Spaces matter. The supervised reply starts with an ordinary space and ends with EOS.

```text
السؤال: أين تسكن مريم؟
الجواب:
```

## How the weights were learned

The original run used seed 731, normal matrix initialization with standard deviation 0.02 and norm scales initialized to one. Each update predicted 32 × 2,048 next-token targets. AdamW used betas (0.9, 0.95), gradient clipping at 1.0 and weight decay 0.1 on matrices other than the tied embedding. The learning rate rose to 0.0003 over the first 2% of updates, then followed cosine decay to 0.00003.

Across 45,777 updates that gives **3,000,041,472 targets**. The [twelve validation measurements](../data/pretraining.csv) come from the shard milestones of Base D. Lower next-token loss did not guarantee that the model could write a coherent paragraph.

The Chat stage made four passes over 45,663 examples, each pass containing 2,092,688 tokens with 499,737 supervised targets. It used seed 30977, 2,656 optimizer updates and peak learning rate 0.00016. The [next two trials](tune.md) each began with this same Chat checkpoint.
