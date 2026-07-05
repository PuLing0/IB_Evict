"""IB-Evict attention-proxy eviction."""

from __future__ import annotations

import torch

from .capkv import _solve_info_matrix
from .utils import gather_by_token_indices, sorted_topk_with_recent_indices


class IBEvictCluster:
    """
    IB-Evict: direct information-bottleneck proxy scoring for KV eviction.

    Scores combine token-wise key/query alignment with a structural key-norm
    signal, then optionally smooth scores with EMA across repeated updates.
    """

    def __init__(
        self,
        max_capacity_prompt: int = 512,
        gamma: float = 0.9,
        alpha: float = 0.0,
        recent_window: int = 32,
    ):
        self.max_capacity_prompt = max_capacity_prompt
        self.gamma = gamma
        self.alpha = alpha
        self.recent_window = recent_window
        self.smoothed_scores: torch.Tensor | None = None

    def reset(
        self,
        max_capacity_prompt: int | None = None,
        gamma: float | None = None,
        alpha: float | None = None,
        recent_window: int | None = None,
    ) -> None:
        """Reset runtime parameters and clear EMA state."""
        if max_capacity_prompt is not None:
            self.max_capacity_prompt = max_capacity_prompt
        if gamma is not None:
            self.gamma = gamma
        if alpha is not None:
            self.alpha = alpha
        if recent_window is not None:
            self.recent_window = recent_window
        self.smoothed_scores = None

    def update_kv(
        self,
        key_states: torch.Tensor,
        query_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        num_key_value_groups: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress K/V tensors from [B, H, S, D] to [B, H, K, D] when needed."""
        _, _, seq_len, _ = key_states.shape
        capacity = self.max_capacity_prompt
        if capacity < 0 or seq_len <= capacity:
            return key_states, value_states
        if capacity == 0:
            return key_states[:, :, :0, :], value_states[:, :, :0, :]

        scores = self._score_tokens(key_states, query_states, value_states, attention_mask, num_key_value_groups)
        if self.smoothed_scores is not None and self.smoothed_scores.shape == scores.shape:
            scores = self.gamma * self.smoothed_scores.to(scores.device) + (1.0 - self.gamma) * scores
        self.smoothed_scores = scores.detach().clone()

        indices = sorted_topk_with_recent_indices(scores, capacity, self.recent_window)
        return gather_by_token_indices(key_states, value_states, indices)

    def _score_tokens(
        self,
        key_states: torch.Tensor,
        query_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        num_key_value_groups: int,
    ) -> torch.Tensor:
        key = key_states.float()
        query = query_states.float()
        value = value_states.float()
        head_dim = key.shape[-1]

        if query.shape[1] != key.shape[1]:
            batch, num_kv_heads, seq_len, _ = key.shape
            query = query.view(batch, num_kv_heads, num_key_value_groups, seq_len, head_dim)
        else:
            query = query.unsqueeze(2)

        score_window = min(max(int(self.recent_window), 1), key.shape[-2])
        query_tail = query[..., -score_window:, :]
        attn_logits = torch.einsum("bhgwd,bhsd->bhgws", query_tail, key) / (head_dim**0.5)
        causal_mask = _recent_causal_mask(score_window, key.shape[-2], key.device)
        attn_logits = attn_logits.masked_fill(~causal_mask.view(1, 1, 1, score_window, key.shape[-2]), -torch.inf)
        semantic_scores = torch.softmax(attn_logits, dim=-1).sum(dim=(2, 3))
        semantic_scores = semantic_scores / (semantic_scores.amax(dim=-1, keepdim=True) + 1e-8)

        weighted_value = value * semantic_scores.unsqueeze(-1)
        info_matrix = torch.einsum("bhsd,bhse->bhde", weighted_value, value)
        eye = torch.eye(value.shape[-1], device=value.device, dtype=value.dtype)
        info_matrix = info_matrix + eye.view(1, 1, value.shape[-1], value.shape[-1])
        solved = _solve_info_matrix(info_matrix, value.transpose(-1, -2)).transpose(-1, -2)
        capacity_scores = torch.einsum("bhsd,bhsd->bhs", solved, value) * semantic_scores
        capacity_scores = capacity_scores / (capacity_scores.amax(dim=-1, keepdim=True) + 1e-8)

        scores = self.alpha * semantic_scores + (1.0 - self.alpha) * capacity_scores

        if attention_mask is not None:
            key_mask = _extract_key_mask(attention_mask, key_states.shape[-2])
            if key_mask is not None:
                scores = scores.masked_fill(~key_mask, float("-inf"))

        return scores


def _extract_key_mask(attention_mask: torch.Tensor, seq_len: int) -> torch.Tensor | None:
    """Convert common HF attention masks into a boolean [B, H-or-1, S] key mask."""
    if attention_mask.dim() == 2:
        if attention_mask.shape[-1] != seq_len:
            return None
        return attention_mask[:, None, :].bool()

    if attention_mask.dim() == 4:
        if attention_mask.shape[-1] != seq_len:
            return None
        last_query_mask = attention_mask[:, :, -1, :]
        return torch.isfinite(last_query_mask) & (last_query_mask >= 0)

    return None


def _recent_causal_mask(query_window: int, seq_len: int, device: torch.device) -> torch.Tensor:
    """Build a [query_window, seq_len] causal mask for the suffix queries."""
    key_positions = torch.arange(seq_len, device=device)
    query_positions = torch.arange(seq_len - query_window, seq_len, device=device)
    return key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
