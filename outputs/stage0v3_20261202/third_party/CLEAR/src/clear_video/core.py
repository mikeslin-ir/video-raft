"""Residual steering, attention aggregation and decoder hooks."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F


def residual_update(full, anchors, alpha=0.15, threshold=0.15):
    """Return frozen-probe delta and diagnostics; gates use strict d > tau.

    Compute cosine and residual sums in float32 even for half-precision backbones.
    """
    f = full.float()
    if not torch.isfinite(f).all():
        raise ValueError("Non-finite full hidden state")
    delta = torch.zeros_like(f)
    diagnostics = {}
    for name, anchor in anchors.items():
        if anchor.shape != full.shape or not torch.isfinite(anchor).all():
            raise ValueError("Invalid anchor shape or non-finite values")
        a = anchor.to(device=f.device, dtype=torch.float32)
        distance = (1 - F.cosine_similarity(f, a, dim=-1)).clamp(0, 2)
        gate = distance > threshold
        delta += alpha * gate.unsqueeze(-1) * (f - a)
        diagnostics[name] = {"distance": distance.tolist(), "active": gate.tolist()}
    return delta.to(full.dtype), diagnostics


def clip_attention_scores(attention, query_positions, clip_positions):
    """Mean query-to-clip attention over heads and tokens.

    attention: [heads, sequence, sequence] or [1, heads, sequence, sequence].
    """
    if attention.ndim == 4:
        if attention.shape[0] != 1:
            raise ValueError("Only batch size one is supported")
        attention = attention[0]
    if attention.ndim != 3 or not query_positions:
        raise ValueError("Expected head/query/key attention and nonempty query tokens")
    rows = attention[:, query_positions, :].float()
    scores = []
    for tokens in clip_positions:
        if not tokens:
            raise ValueError("Every clip must have visual tokens")
        scores.append(rows[:, :, tokens].mean())
    return torch.stack(scores)


def select_clips(scores, k):
    """Stable ties favor earlier clips; returned clips preserve chronology."""
    if scores.ndim != 1 or not torch.isfinite(scores).all() or not 1 <= k <= len(scores):
        raise ValueError("Invalid clip scores or k")
    return sorted(torch.argsort(scores, descending=True, stable=True)[:k].tolist())


def _hidden(output):
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError("Decoder layer must return a tensor or tuple with hidden state first")


@contextmanager
def capture_states(layers, selected, position):
    states, handles = {}, []

    def make_hook(index):
        def hook(module, args, output):
            h = _hidden(output)
            if h.shape[0] != 1 or not 0 <= position < h.shape[1]:
                raise ValueError("Invalid decision position / batch size")
            states[index] = h[:, position, :].detach().clone()

        return hook

    try:
        for index in selected:
            handles.append(layers[index].register_forward_hook(make_hook(index)))
        yield states
        if set(states) != set(selected):
            raise RuntimeError("Not all decoder capture hooks fired")
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def inject_states(layers, deltas, position, prompt_length):
    """Inject frozen residuals once per layer at the prefill decision position.

    Deltas come from unmodified full/probe passes. Earlier injections propagate
    through subsequent layers while each residual remains fixed.
    """
    handles, fired = [], set()

    def make_hook(index):
        def hook(module, args, output):
            h = _hidden(output)
            if index in fired:
                return output
            if h.shape[0] != 1 or h.shape[1] != prompt_length:
                raise RuntimeError("Steering must start with a complete unpadded prefill")
            changed = h.clone()
            changed[:, position, :] += deltas[index].to(h.device, h.dtype)
            fired.add(index)
            return changed if isinstance(output, torch.Tensor) else (changed, *output[1:])

        return hook

    try:
        for index in deltas:
            handles.append(layers[index].register_forward_hook(make_hook(index)))
        yield fired
        if fired != set(deltas):
            raise RuntimeError("Not all steering hooks fired")
    finally:
        for handle in handles:
            handle.remove()
