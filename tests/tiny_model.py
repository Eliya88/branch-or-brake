"""A tiny random Qwen2 model for CPU tests of the runtime, probes and annotation.

It has the R1-Distill layout in miniature: grouped-query attention, a vocabulary padded
past the tokenizer's ids, and untied embeddings. Tests import this only after
`pytest.importorskip("torch")`.
"""

from __future__ import annotations

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

# Matches the R1-Distill tokenizer (151,665 ids) and its padded output layer (C.7).
REAL_VOCAB = 151_665
PADDED_VOCAB = 152_064


def tiny_qwen2(
    vocab_size: int = 512,
    layers: int = 4,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
        attn_implementation="sdpa",
    )
    model = Qwen2ForCausalLM(cfg).to(dtype)
    # Larger logits than the default init, so sampled and greedy paths differ visibly.
    with torch.no_grad():
        model.lm_head.weight.mul_(20.0)
    return model.eval()


@torch.inference_mode()
def reference_last_logits(model, ids: list[int]) -> torch.Tensor:
    """Logits at the last position from one plain forward over `ids`."""
    t = torch.tensor([ids])
    return model(input_ids=t).logits[0, -1].float()
