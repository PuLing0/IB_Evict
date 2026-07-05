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
