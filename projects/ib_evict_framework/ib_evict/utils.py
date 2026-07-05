"""Small tensor helpers shared by KV eviction methods."""

from __future__ import annotations

import torch


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand grouped-query KV heads from [B, H_kv, S, D] to [B, H_q, S, D]."""
    if n_rep == 1:
        return hidden_states

    batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch,
        num_key_value_heads,
        n_rep,
        seq_len,
        head_dim,
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, seq_len, head_dim)


def gather_by_token_indices(
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather K/V tensors along the token dimension using [B, H, K] indices."""
    head_dim = key_states.shape[-1]
    gather_index = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
    return (
        key_states.gather(dim=2, index=gather_index),
        value_states.gather(dim=2, index=gather_index),
    )


def sorted_topk_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Return top-k token indices sorted into original sequence order."""
    _, indices = torch.topk(scores, k=k, dim=-1)
    return torch.sort(indices, dim=-1).values


def sorted_topk_with_recent_indices(scores: torch.Tensor, k: int, recent_window: int = 0) -> torch.Tensor:
    """
    Return top-k indices while force-keeping a recent suffix when budget allows.

    LongBench prompts usually place the question and output instruction at the
    end of the prompt. Keeping a small recent suffix matches the SnapKV-style
    cache policy used by the reference project and prevents global top-k from
    discarding that tail.
    """
    seq_len = scores.shape[-1]
    if k >= seq_len:
        base = torch.arange(seq_len, device=scores.device)
        return base.view(1, 1, seq_len).expand(*scores.shape[:-1], seq_len)

    recent = min(max(int(recent_window), 0), k)
    if recent == 0 or k <= recent:
        return sorted_topk_indices(scores, k)

    prefix_len = seq_len - recent
    score_budget = k - recent
    prefix_indices = sorted_topk_indices(scores[..., :prefix_len], score_budget)

    suffix = torch.arange(prefix_len, seq_len, device=scores.device)
    suffix = suffix.view(1, 1, recent).expand(*scores.shape[:-1], recent)
    return torch.cat([prefix_indices, suffix], dim=-1)
