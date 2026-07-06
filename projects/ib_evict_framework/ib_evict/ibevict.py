"""IB-Evict attention-proxy eviction."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .capkv import CapKVCluster, _solve_info_matrix
from .utils import gather_by_token_indices, sorted_topk_indices, sorted_topk_with_recent_indices


class IBEvictCluster:
    """
    IB-Evict: direct information-bottleneck proxy scoring for KV eviction.

    Scores combine full-prefill softmax attention mass with a configurable
    structural or coverage signal. Signals are fused by rank instead of raw
    value to avoid scale drift between attention-like and diversity-like
    distributions.
    """

    def __init__(
        self,
        max_capacity_prompt: int = 512,
        tau: float = 1.0,
        gamma: float = 0.9,
        alpha: float = 0.7,
        recent_window: int = 32,
        diversity_anchor_count: int = 512,
        structural_mode: str = "query_top1",
        selection_mode: str = "topk",
        rerank_anchor_count: int = 128,
        rerank_penalty: float = 0.2,
        layer_idx: int | None = None,
        layer_score_memory: dict[int, torch.Tensor] | None = None,
    ):
        self.max_capacity_prompt = max_capacity_prompt
        self.tau = tau
        self.gamma = gamma
        self.alpha = alpha
        self.recent_window = recent_window
        self.diversity_anchor_count = diversity_anchor_count
        self.structural_mode = _validate_structural_mode(structural_mode)
        self.selection_mode = _validate_selection_mode(selection_mode)
        self.rerank_anchor_count = rerank_anchor_count
        self.rerank_penalty = rerank_penalty
        self.layer_idx = layer_idx
        self.layer_score_memory = layer_score_memory
        self.smoothed_scores: torch.Tensor | None = None

    def reset(
        self,
        max_capacity_prompt: int | None = None,
        tau: float | None = None,
        gamma: float | None = None,
        alpha: float | None = None,
        recent_window: int | None = None,
        diversity_anchor_count: int | None = None,
        structural_mode: str | None = None,
        selection_mode: str | None = None,
        rerank_anchor_count: int | None = None,
        rerank_penalty: float | None = None,
    ) -> None:
        """Reset runtime parameters and clear EMA state."""
        if max_capacity_prompt is not None:
            self.max_capacity_prompt = max_capacity_prompt
        if tau is not None:
            self.tau = tau
        if gamma is not None:
            self.gamma = gamma
        if alpha is not None:
            self.alpha = alpha
        if recent_window is not None:
            self.recent_window = recent_window
        if diversity_anchor_count is not None:
            self.diversity_anchor_count = diversity_anchor_count
        if structural_mode is not None:
            self.structural_mode = _validate_structural_mode(structural_mode)
        if selection_mode is not None:
            self.selection_mode = _validate_selection_mode(selection_mode)
        if rerank_anchor_count is not None:
            self.rerank_anchor_count = rerank_anchor_count
        if rerank_penalty is not None:
            self.rerank_penalty = rerank_penalty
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
        scores = self._smooth_across_layers(scores)
        if self.smoothed_scores is not None and self.smoothed_scores.shape == scores.shape:
            scores = self.gamma * self.smoothed_scores.to(scores.device) + (1.0 - self.gamma) * scores
        self.smoothed_scores = scores.detach().clone()

        if self.selection_mode == "capkv_fusion":
            capkv_scores = CapKVCluster(
                max_capacity_prompt=capacity,
                tau=self.tau,
                recent_window=self.recent_window,
            )._score_tokens(key_states, query_states, value_states, attention_mask, num_key_value_groups)
            scores = _capkv_fusion_scores(capkv_scores, scores, self.rerank_penalty)
            indices = sorted_topk_with_recent_indices(scores, capacity, self.recent_window)
        elif self.selection_mode == "capkv_boundary":
            capkv_scores = CapKVCluster(
                max_capacity_prompt=capacity,
                tau=self.tau,
                recent_window=self.recent_window,
            )._score_tokens(key_states, query_states, value_states, attention_mask, num_key_value_groups)
            indices = _capkv_boundary_indices(capkv_scores, scores, capacity, self.recent_window, self.rerank_penalty)
        else:
            indices = self._select_indices(scores, value_states.float(), capacity)
        return gather_by_token_indices(key_states, value_states, indices)

    def _select_indices(
        self,
        scores: torch.Tensor,
        value_states: torch.Tensor,
        capacity: int,
    ) -> torch.Tensor:
        if self.selection_mode == "topk":
            return sorted_topk_with_recent_indices(scores, capacity, self.recent_window)
        if self.selection_mode == "value_nms":
            return _score_aware_value_nms_indices(
                scores,
                value_states,
                capacity,
                self.recent_window,
                self.rerank_anchor_count,
                self.rerank_penalty,
            )
        if self.selection_mode == "leverage_rerank":
            reranked_scores = _leverage_rerank_scores(scores, value_states)
            return sorted_topk_with_recent_indices(reranked_scores, capacity, self.recent_window)
        raise ValueError(f"Unsupported selection_mode: {self.selection_mode}")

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

        semantic_scores, query_top1_scores = _full_prefill_attention_signals(
            query,
            key,
            attention_mask,
            chunk_size=max(int(self.recent_window), 1),
        )

        semantic_ranks = _rank_scores(semantic_scores)
        structural_ranks = self._structural_ranks(key, value, query_top1_scores)
        scores = self.alpha * semantic_ranks + (1.0 - self.alpha) * structural_ranks

        if attention_mask is not None:
            key_mask = _extract_key_mask(attention_mask, key_states.shape[-2])
            if key_mask is not None:
                scores = scores.masked_fill(~key_mask, float("-inf"))

        return scores

    def _structural_ranks(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        query_top1_scores: torch.Tensor,
    ) -> torch.Tensor:
        if self.structural_mode == "key_norm":
            return _rank_scores(key.norm(dim=-1))
        if self.structural_mode == "value_cosine":
            return _rank_scores(_value_cosine_diversity_scores(value, self.diversity_anchor_count))
        if self.structural_mode == "query_top1":
            return _rank_scores(query_top1_scores)
        if self.structural_mode == "hybrid":
            value_ranks = _rank_scores(_value_cosine_diversity_scores(value, self.diversity_anchor_count))
            query_top1_ranks = _rank_scores(query_top1_scores)
            return 0.5 * value_ranks + 0.5 * query_top1_ranks
        raise ValueError(f"Unsupported structural_mode: {self.structural_mode}")

    def _smooth_across_layers(self, scores: torch.Tensor) -> torch.Tensor:
        if self.layer_idx is None or self.layer_score_memory is None:
            return scores

        previous = self.layer_score_memory.get(self.layer_idx - 1)
        if previous is not None and previous.shape == scores.shape:
            scores = self.gamma * previous.to(scores.device) + (1.0 - self.gamma) * scores
        self.layer_score_memory[self.layer_idx] = scores.detach().clone()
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


def _validate_structural_mode(structural_mode: str) -> str:
    structural_mode = structural_mode.lower()
    valid_modes = {"key_norm", "value_cosine", "query_top1", "hybrid"}
    if structural_mode not in valid_modes:
        raise ValueError(f"Unsupported IB-Evict structural_mode: {structural_mode}")
    return structural_mode


def _validate_selection_mode(selection_mode: str) -> str:
    selection_mode = selection_mode.lower()
    valid_modes = {"topk", "value_nms", "leverage_rerank", "capkv_fusion", "capkv_boundary"}
    if selection_mode not in valid_modes:
        raise ValueError(f"Unsupported IB-Evict selection_mode: {selection_mode}")
    return selection_mode


def _capkv_fusion_scores(capkv_scores: torch.Tensor, ib_scores: torch.Tensor, ib_weight: float) -> torch.Tensor:
    """Use CapKV as a strong floor and IB-Evict scores as a small boundary signal."""
    ib_weight = min(max(float(ib_weight), 0.0), 1.0)
    fused = (1.0 - ib_weight) * _rank_scores(capkv_scores) + ib_weight * _rank_scores(ib_scores)
    return fused.masked_fill(torch.isneginf(capkv_scores) | torch.isneginf(ib_scores), float("-inf"))


def _capkv_boundary_indices(
    capkv_scores: torch.Tensor,
    ib_scores: torch.Tensor,
    k: int,
    recent_window: int,
    ib_fraction: float,
) -> torch.Tensor:
    """Keep most CapKV tokens and fill only the boundary budget with IB tokens."""
    seq_len = capkv_scores.shape[-1]
    if k >= seq_len:
        base = torch.arange(seq_len, device=capkv_scores.device)
        return base.view(1, 1, seq_len).expand(*capkv_scores.shape[:-1], seq_len)

    recent = min(max(int(recent_window), 0), k)
    if recent == 0 or k <= recent:
        return _boundary_mix_indices(capkv_scores, ib_scores, k, ib_fraction)

    prefix_len = seq_len - recent
    score_budget = k - recent
    prefix_indices = _boundary_mix_indices(
        capkv_scores[..., :prefix_len],
        ib_scores[..., :prefix_len],
        score_budget,
        ib_fraction,
    )

    suffix = torch.arange(prefix_len, seq_len, device=capkv_scores.device)
    suffix = suffix.view(1, 1, recent).expand(*capkv_scores.shape[:-1], recent)
    return torch.cat([prefix_indices, suffix], dim=-1)


def _boundary_mix_indices(
    capkv_scores: torch.Tensor,
    ib_scores: torch.Tensor,
    k: int,
    ib_fraction: float,
) -> torch.Tensor:
    ib_budget = int(round(k * min(max(float(ib_fraction), 0.0), 1.0)))
    ib_budget = min(max(ib_budget, 0), k)
    capkv_budget = k - ib_budget

    if ib_budget == 0:
        return sorted_topk_indices(capkv_scores, k)
    if capkv_budget == 0:
        return sorted_topk_indices(ib_scores, k)

    capkv_indices = sorted_topk_indices(capkv_scores, capkv_budget)
    selected = torch.zeros_like(capkv_scores, dtype=torch.bool)
    selected.scatter_(-1, capkv_indices, True)
    masked_ib_scores = ib_scores.masked_fill(selected, float("-inf"))
    ib_indices = sorted_topk_indices(masked_ib_scores, ib_budget)
    return torch.sort(torch.cat([capkv_indices, ib_indices], dim=-1), dim=-1).values


def _leverage_rerank_scores(scores: torch.Tensor, value: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Re-rank relevance scores with a CapKV-style value leverage conditional gain.

    Unlike CapKV, the weights come from IB-Evict's full-prefill semantic and
    coverage score rather than recent-query attention only.
    """
    value = value.float()
    relevance = torch.nan_to_num(scores.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)

    weighted_value = value * relevance.unsqueeze(-1)
    info_matrix = torch.einsum("bhsd,bhse->bhde", weighted_value, value)
    eye = torch.eye(value.shape[-1], device=value.device, dtype=value.dtype)
    info_matrix = info_matrix + (1.0 + eps) * eye.view(1, 1, value.shape[-1], value.shape[-1])

    solved = _solve_info_matrix(info_matrix, value.transpose(-1, -2)).transpose(-1, -2)
    leverage = torch.einsum("bhsd,bhsd->bhs", solved, value).clamp_min(0.0)
    reranked = relevance * _rank_scores(leverage)
    return reranked.masked_fill(torch.isneginf(scores), float("-inf"))


def _score_aware_value_nms_indices(
    scores: torch.Tensor,
    value: torch.Tensor,
    k: int,
    recent_window: int,
    anchor_count: int,
    penalty: float,
    anchor_chunk_size: int = 128,
) -> torch.Tensor:
    """
    Select top-k after penalizing candidates redundant with higher-score values.

    This is a one-pass MMR-like approximation: high-relevance tokens become
    coverage anchors, and lower-relevance tokens similar to those anchors are
    demoted. It keeps the recent suffix policy unchanged.
    """
    seq_len = scores.shape[-1]
    if k >= seq_len:
        base = torch.arange(seq_len, device=scores.device)
        return base.view(1, 1, seq_len).expand(*scores.shape[:-1], seq_len)

    recent = min(max(int(recent_window), 0), k)
    if recent == 0 or k <= recent:
        return sorted_topk_indices(_value_nms_adjusted_scores(scores, value, anchor_count, penalty, anchor_chunk_size), k)

    prefix_len = seq_len - recent
    score_budget = k - recent
    adjusted_prefix = _value_nms_adjusted_scores(
        scores[..., :prefix_len],
        value[..., :prefix_len, :],
        anchor_count,
        penalty,
        anchor_chunk_size,
    )
    prefix_indices = sorted_topk_indices(adjusted_prefix, score_budget)

    suffix = torch.arange(prefix_len, seq_len, device=scores.device)
    suffix = suffix.view(1, 1, recent).expand(*scores.shape[:-1], recent)
    return torch.cat([prefix_indices, suffix], dim=-1)


def _value_nms_adjusted_scores(
    scores: torch.Tensor,
    value: torch.Tensor,
    anchor_count: int,
    penalty: float,
    anchor_chunk_size: int,
) -> torch.Tensor:
    seq_len = scores.shape[-1]
    if seq_len <= 1 or penalty <= 0.0:
        return scores

    anchor_count = min(seq_len, max(int(anchor_count), 1))
    anchor_scores, anchor_positions = torch.topk(scores, k=anchor_count, dim=-1)
    normalized_value = F.normalize(value.float(), dim=-1)
    token_positions = torch.arange(seq_len, device=scores.device)
    max_similarity = torch.zeros_like(scores, dtype=torch.float32)

    for start in range(0, anchor_count, anchor_chunk_size):
        end = min(start + anchor_chunk_size, anchor_count)
        positions = anchor_positions[..., start:end]
        anchors = normalized_value.gather(
            dim=2,
            index=positions.unsqueeze(-1).expand(-1, -1, -1, normalized_value.shape[-1]),
        )
        similarity = torch.einsum("bhsd,bhad->bhsa", normalized_value, anchors)
        similarity = similarity.clamp_min(0.0)

        stronger_or_equal = anchor_scores[..., start:end].unsqueeze(-2) >= scores.unsqueeze(-1)
        self_mask = token_positions.view(1, 1, seq_len, 1).eq(positions.unsqueeze(-2))
        similarity = similarity.masked_fill(~stronger_or_equal | self_mask, 0.0)
        max_similarity = torch.maximum(max_similarity, similarity.amax(dim=-1))

    return scores - float(penalty) * max_similarity.to(dtype=scores.dtype)


def _full_prefill_attention_signals(
    query: torch.Tensor,
    key: torch.Tensor,
    attention_mask: torch.Tensor | None,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Aggregate causal softmax attention and top-1 coverage from all prefill queries.

    This computes mean_q,group softmax(QK^T/sqrt(d)) without materializing the
    full [Q, K] matrix at once, and also counts how often each key is the
    highest-logit token for a query. `query` is [B, H_kv, G, S, D] and `key`
    is [B, H_kv, S, D].
    """
    seq_len = key.shape[-2]
    head_dim = key.shape[-1]
    attention_scores = torch.zeros(key.shape[:-1], device=key.device, dtype=torch.float32)
    top1_scores = torch.zeros_like(attention_scores)
    normalizer = 0

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        query_chunk = query[..., start:end, :]
        logits = torch.einsum("bhgqd,bhkd->bhgqk", query_chunk, key) / (head_dim**0.5)

        causal_mask = _causal_mask_for_query_range(start, end, seq_len, key.device)
        logits = logits.masked_fill(~causal_mask.view(1, 1, 1, end - start, seq_len), -torch.inf)
        logits = _apply_attention_mask_to_logits(logits, attention_mask, start, end, seq_len)

        weights = torch.softmax(logits, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        attention_scores = attention_scores + weights.sum(dim=(2, 3))

        valid_queries = torch.isfinite(logits).any(dim=-1)
        top1_indices = logits.argmax(dim=-1)
        top1_values = valid_queries.to(dtype=top1_scores.dtype)
        top1_scores.scatter_add_(-1, top1_indices.reshape(*top1_indices.shape[:-2], -1), top1_values.reshape(*top1_values.shape[:-2], -1))
        normalizer += query.shape[2] * (end - start)

    normalizer = max(normalizer, 1)
    return attention_scores / normalizer, top1_scores / normalizer


def _value_cosine_diversity_scores(
    value: torch.Tensor,
    max_anchors: int,
    anchor_chunk_size: int = 128,
) -> torch.Tensor:
    """
    Approximate value-space diversity without CapKV's matrix inverse.

    For each token, score how dissimilar its value vector is from uniformly
    sampled value anchors. When S <= max_anchors this is exact max-cosine
    redundancy against all other tokens; for longer prompts it is an anchor
    approximation that keeps cost O(S * max_anchors * D).
    """
    batch, num_heads, seq_len, _ = value.shape
    if seq_len <= 1:
        return torch.ones(batch, num_heads, seq_len, device=value.device, dtype=torch.float32)

    anchor_count = min(seq_len, max(int(max_anchors), 1))
    anchor_positions = torch.linspace(0, seq_len - 1, steps=anchor_count, device=value.device).round().long()
    anchor_positions = torch.unique(anchor_positions, sorted=True)
    anchor_count = int(anchor_positions.numel())
    if anchor_count == 0:
        return torch.ones(batch, num_heads, seq_len, device=value.device, dtype=torch.float32)

    normalized_value = F.normalize(value, dim=-1)
    token_positions = torch.arange(seq_len, device=value.device)
    max_similarity = torch.full(
        (batch, num_heads, seq_len),
        -torch.inf,
        device=value.device,
        dtype=torch.float32,
    )

    for start in range(0, anchor_count, anchor_chunk_size):
        end = min(start + anchor_chunk_size, anchor_count)
        positions = anchor_positions[start:end]
        anchors = normalized_value.index_select(dim=2, index=positions)
        similarity = torch.einsum("bhsd,bhad->bhsa", normalized_value, anchors)

        self_mask = token_positions.view(1, 1, seq_len, 1).eq(positions.view(1, 1, 1, -1))
        similarity = similarity.masked_fill(self_mask, -torch.inf)
        max_similarity = torch.maximum(max_similarity, similarity.amax(dim=-1))

    max_similarity = torch.where(torch.isfinite(max_similarity), max_similarity, torch.zeros_like(max_similarity))
    return 1.0 - max_similarity


def _apply_attention_mask_to_logits(
    logits: torch.Tensor,
    attention_mask: torch.Tensor | None,
    query_start: int,
    query_end: int,
    seq_len: int,
) -> torch.Tensor:
    if attention_mask is None:
        return logits

    if attention_mask.dim() == 2:
        if attention_mask.shape[-1] != seq_len:
            return logits
        key_mask = attention_mask[:, None, None, None, :].bool()
        return logits.masked_fill(~key_mask, -torch.inf)

    if attention_mask.dim() == 4:
        if attention_mask.shape[-1] != seq_len:
            return logits
        if attention_mask.shape[-2] >= query_end:
            mask = attention_mask[:, :, query_start:query_end, :]
        elif attention_mask.shape[-2] == 1:
            mask = attention_mask
        else:
            return logits

        if mask.dtype == torch.bool:
            return logits.masked_fill(~mask[:, :, None, :, :], -torch.inf)
        return logits + mask[:, :, None, :, :].to(dtype=logits.dtype, device=logits.device)

    return logits


def _causal_mask_for_query_range(
    query_start: int,
    query_end: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a [query_chunk, seq_len] causal mask for arbitrary query positions."""
    key_positions = torch.arange(seq_len, device=device)
    query_positions = torch.arange(query_start, query_end, device=device)
    return key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)


def _rank_scores(scores: torch.Tensor) -> torch.Tensor:
    """Convert arbitrary token scores to rank scores in [0, 1], higher is better."""
    seq_len = scores.shape[-1]
    if seq_len == 1:
        return torch.ones_like(scores, dtype=torch.float32)

    order = torch.argsort(scores, dim=-1, descending=True)
    rank_values = torch.linspace(1.0, 0.0, steps=seq_len, device=scores.device, dtype=torch.float32)
    rank_values = rank_values.view(*([1] * (scores.dim() - 1)), seq_len).expand_as(scores)
    ranks = torch.empty_like(scores, dtype=torch.float32)
    ranks.scatter_(-1, order, rank_values)
    return ranks
