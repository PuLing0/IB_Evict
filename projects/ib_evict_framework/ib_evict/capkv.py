"""CapKV leverage-score eviction."""

from __future__ import annotations

import torch

from .utils import gather_by_token_indices, sorted_topk_with_recent_indices


class CapKVCluster:
    """
    CapKV: capacity-aware KV cache eviction using query-weighted leverage scores.

    The implementation follows the lightweight framework plan:
      1. mu_q = mean(query vectors)
      2. w_i = exp(k_i dot mu_q * tau)
      3. A = I + sum_i w_i v_i v_i^T
      4. score_i = w_i * v_i^T A^{-1} v_i
      5. keep the top-K tokens per batch/head
    """

    def __init__(
        self,
        max_capacity_prompt: int = 512,
        tau: float = 1.0,
        eps: float = 1e-6,
        recent_window: int = 32,
    ):
        self.max_capacity_prompt = max_capacity_prompt
        self.tau = tau
        self.eps = eps
        self.recent_window = recent_window

    def reset(
        self,
        max_capacity_prompt: int | None = None,
        tau: float | None = None,
        recent_window: int | None = None,
    ) -> None:
        """Reset runtime parameters for a new evaluation setting."""
        if max_capacity_prompt is not None:
            self.max_capacity_prompt = max_capacity_prompt
        if tau is not None:
            self.tau = tau
        if recent_window is not None:
            self.recent_window = recent_window

    def update_kv(
        self,
        key_states: torch.Tensor,
        query_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        num_key_value_groups: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compress K/V tensors from [B, H, S, D] to [B, H, K, D] when S > K.
        """
        _, _, seq_len, _ = key_states.shape
        capacity = self.max_capacity_prompt
        if capacity < 0 or seq_len <= capacity:
            return key_states, value_states
        if capacity == 0:
            return key_states[:, :, :0, :], value_states[:, :, :0, :]

        scores = self._score_tokens(
            key_states,
            query_states,
            value_states,
            attention_mask,
            num_key_value_groups,
        )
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

        if query.shape[1] != key.shape[1]:
            batch, num_kv_heads, seq_len, head_dim = key.shape
            query = query.view(batch, num_kv_heads, num_key_value_groups, seq_len, head_dim)
        else:
            query = query.unsqueeze(2)

        score_window = min(max(int(self.recent_window), 1), key.shape[-2])
        query_tail = query[..., -score_window:, :]
        logits = torch.einsum("bhgwd,bhsd->bhgws", query_tail, key) / (key.shape[-1] ** 0.5)
        logits = logits * self.tau
        causal_mask = _recent_causal_mask(score_window, key.shape[-2], key.device)
        logits = logits.masked_fill(~causal_mask.view(1, 1, 1, score_window, key.shape[-2]), -torch.inf)
        weights = torch.softmax(logits, dim=-1).sum(dim=(2, 3))
        weights = weights / (weights.amax(dim=-1, keepdim=True) + 1e-12)

        if attention_mask is not None:
            key_mask = _extract_key_mask(attention_mask, key_states.shape[-2])
            if key_mask is not None:
                weights = weights.masked_fill(~key_mask, 0.0)

        eye = torch.eye(value.shape[-1], device=value.device, dtype=value.dtype)
        weighted_value = value * weights.unsqueeze(-1)
        info_matrix = torch.einsum("bhsd,bhse->bhde", weighted_value, value)
        info_matrix = info_matrix + (1.0 + self.eps) * eye.view(1, 1, value.shape[-1], value.shape[-1])

        solved = _solve_info_matrix(info_matrix, value.transpose(-1, -2)).transpose(-1, -2)
        leverage = torch.einsum("bhsd,bhsd->bhs", solved, value)
        scores = weights * leverage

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


def _solve_info_matrix(info_matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    solved, info = torch.linalg.solve_ex(info_matrix, rhs)
    if torch.count_nonzero(info).item() == 0:
        return solved

    fallback = torch.matmul(torch.linalg.pinv(info_matrix), rhs)
    failed = info.ne(0).view(*info.shape, 1, 1)
    return torch.where(failed, fallback, solved)


def _recent_causal_mask(query_window: int, seq_len: int, device: torch.device) -> torch.Tensor:
    """Build a [query_window, seq_len] causal mask for the suffix queries."""
    key_positions = torch.arange(seq_len, device=device)
    query_positions = torch.arange(seq_len - query_window, seq_len, device=device)
    return key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
