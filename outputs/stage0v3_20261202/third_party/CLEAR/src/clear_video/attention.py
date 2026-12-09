"""Memory-efficient query-to-visual attention scoring."""

from contextlib import contextmanager
from copy import copy

import torch


def selected_attention_scores(
    query,
    key,
    query_positions,
    clip_positions,
    scaling=None,
    attention_mask=None,
    causal=True,
    query_chunk=32,
):
    """Mean attention over heads, query tokens and clip tokens using causal-key normalization.

    Inputs are post-RoPE Q/K [1, heads, sequence, head_dim]; grouped-query attention
    is supported. Memory for probabilities is O(query_chunk * sequence) per head.
    The output is mathematically identical to selecting rows from eager attention.
    """
    if query.ndim != 4 or key.ndim != 4 or query.shape[0] != 1 or key.shape[0] != 1:
        raise ValueError("Expected batch-one Q/K tensors")
    if not query_positions or not clip_positions or any(not c for c in clip_positions):
        raise ValueError("Empty query or visual clip mapping")
    heads, length, width = query.shape[1:]
    keys = key.shape[-2]
    if length != keys:
        raise ValueError("Attention scoring requires an uncached full prefill")
    if heads % key.shape[1]:
        raise ValueError("Q heads must be divisible by KV heads")
    device = query.device
    positions = torch.tensor(query_positions, device=device)
    clips = [torch.tensor(p, device=device) for p in clip_positions]
    if min(query_positions) < 0 or max(query_positions) >= length:
        raise ValueError("Query positions out of bounds")
    if any(int(p.min()) < 0 or int(p.max()) >= keys for p in clips):
        raise ValueError("Visual positions out of bounds")
    scale = width**-0.5 if scaling is None else scaling
    scores = torch.zeros(len(clips), device=device, dtype=torch.float32)
    key_indices = torch.arange(keys, device=device)
    for head in range(heads):
        kh = key[0, head // (heads // key.shape[1])].float()
        for rows in positions.split(query_chunk):
            logits = query[0, head, rows].float() @ kh.T * scale
            if causal:
                logits.masked_fill_(key_indices[None] > rows[:, None], -torch.inf)
            if attention_mask is not None:
                if attention_mask.ndim != 4:
                    raise ValueError("Expected a 4-D additive/bool mask or None")
                mask = attention_mask[0, 0 if attention_mask.shape[1] == 1 else head]
                mask = mask.expand(length, keys)[rows, :keys]
                if mask.dtype == torch.bool:
                    logits.masked_fill_(~mask, -torch.inf)
                else:
                    logits += mask.float()
            probabilities = logits.softmax(dim=-1)
            if not torch.isfinite(probabilities).all():
                raise ValueError("Attention contains fully masked or nonfinite query rows")
            for i, tokens in enumerate(clips):
                scores[i] += probabilities[:, tokens].sum() / len(tokens)
    return scores / (heads * len(query_positions))


@contextmanager
def capture_hf_attention(module, query_positions, clip_positions):
    """Capture query-to-visual attention from a selected SDPA module.

    Uses Transformers AttentionInterface (4.51 / 4.57). Restores the module
    configuration and callback on context exit.
    """
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def implementation(target, query, key, value, attention_mask, **kwargs):
        callback = getattr(target, "_clear_attention_callback", None)
        if callback is not None:
            callback(query, key, attention_mask, kwargs.get("scaling"))
        return sdpa_attention_forward(target, query, key, value, attention_mask, **kwargs)

    AttentionInterface.register("clear_probe_sdpa", implementation)
    old_config = module.config
    if old_config._attn_implementation != "sdpa":
        raise ValueError("CLEAR attention capture expects the SDPA backend")
    if hasattr(module, "_clear_attention_callback"):
        raise RuntimeError("Concurrent/reentrant probing on one model is unsupported")
    result = {}

    def callback(q, k, mask, scaling):
        result["scores"] = selected_attention_scores(
            q,
            k,
            query_positions,
            clip_positions,
            scaling,
            mask,
            causal=getattr(module, "is_causal", True),
        )

    try:
        module.config = copy(old_config)
        module.config._attn_implementation = "clear_probe_sdpa"
        module._clear_attention_callback = callback
        yield result
    finally:
        module.config = old_config
        if hasattr(module, "_clear_attention_callback"):
            del module._clear_attention_callback
