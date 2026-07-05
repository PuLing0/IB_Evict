"""CapKV leverage-score eviction."""

from __future__ import annotations

import torch

from .utils import gather_by_token_indices, repeat_kv, sorted_topk_indices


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

    def __init__(self, max_capacity_prompt: int = 512, tau: float = 5.0, eps: float = 1e-6):
        self.max_capacity_prompt = max_capacity_prompt
        self.tau = tau
        self.eps = eps

    def reset(self, max_capacity_prompt: int | None = None, tau: float | None = None) -> None:
        """Reset runtime parameters for a new evaluation setting."""
        if max_capacity_prompt is not None:
            self.max_capacity_prompt = max_capacity_prompt
        if tau is not None:
            self.tau = tau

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
        if key_states.shape[1] != query_states.shape[1]:
            key_states = repeat_kv(key_states, num_key_value_groups)
            value_states = repeat_kv(value_states, num_key_value_groups)

        _, _, seq_len, head_dim = key_states.shape
        capacity = self.max_capacity_prompt
        if capacity < 0 or seq_len <= capacity:
            return key_states, value_states
        if capacity == 0:
            return key_states[:, :, :0, :], value_states[:, :, :0, :]

        scores = self._score_tokens(key_states, query_states, value_states, attention_mask)
        indices = sorted_topk_indices(scores, capacity)
        return gather_by_token_indices(key_states, value_states, indices)

    def _score_tokens(
        self,
        key_states: torch.Tensor,
        query_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        original_dtype = value_states.dtype
        key = key_states.float()
        query = query_states.float()
        value = value_states.float()

        mu_q = query.mean(dim=2)
        dot = torch.einsum("bhsd,bhd->bhs", key, mu_q)
        weights = torch.exp(torch.clamp(dot * self.tau, min=-30.0, max=30.0))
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

        return scores.to(original_dtype if original_dtype.is_floating_point else torch.float32)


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
