"""IB-Evict attention-proxy eviction."""

from __future__ import annotations

import torch

from .utils import gather_by_token_indices, repeat_kv, sorted_topk_indices


class IBEvictCluster:
    """
    IB-Evict: direct information-bottleneck proxy scoring for KV eviction.

    Scores combine token-wise key/query alignment with a structural key-norm
    signal, then optionally smooth scores with EMA across repeated updates.
    """

    def __init__(self, max_capacity_prompt: int = 512, gamma: float = 0.9, alpha: float = 0.7):
        self.max_capacity_prompt = max_capacity_prompt
        self.gamma = gamma
        self.alpha = alpha
        self.smoothed_scores: torch.Tensor | None = None

    def reset(
        self,
        max_capacity_prompt: int | None = None,
        gamma: float | None = None,
        alpha: float | None = None,
    ) -> None:
        """Reset runtime parameters and clear EMA state."""
        if max_capacity_prompt is not None:
            self.max_capacity_prompt = max_capacity_prompt
        if gamma is not None:
            self.gamma = gamma
        if alpha is not None:
            self.alpha = alpha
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
        if key_states.shape[1] != query_states.shape[1]:
            key_states = repeat_kv(key_states, num_key_value_groups)
            value_states = repeat_kv(value_states, num_key_value_groups)

        _, _, seq_len, _ = key_states.shape
        capacity = self.max_capacity_prompt
        if capacity < 0 or seq_len <= capacity:
            return key_states, value_states
        if capacity == 0:
            return key_states[:, :, :0, :], value_states[:, :, :0, :]

        scores = self._score_tokens(key_states, query_states, attention_mask)
        if self.smoothed_scores is not None and self.smoothed_scores.shape == scores.shape:
            scores = self.gamma * self.smoothed_scores.to(scores.device) + (1.0 - self.gamma) * scores
        self.smoothed_scores = scores.detach().clone()

        indices = sorted_topk_indices(scores, capacity)
        return gather_by_token_indices(key_states, value_states, indices)

    def _score_tokens(
        self,
        key_states: torch.Tensor,
        query_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        key = key_states.float()
        query = query_states.float()
        head_dim = key.shape[-1]

        semantic_scores = torch.einsum("bhsd,bhsd->bhs", query, key) / (head_dim**0.5)

        structural_scores = key.norm(dim=-1)
        structural_scores = structural_scores / (structural_scores.amax(dim=-1, keepdim=True) + 1e-8)

        scores = self.alpha * semantic_scores + (1.0 - self.alpha) * structural_scores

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
