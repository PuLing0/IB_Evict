import torch

from ib_evict.ibevict import (
    IBEvictCluster,
    _capkv_boundary_indices,
    _capkv_fusion_scores,
    _leverage_rerank_scores,
    _score_aware_value_nms_indices,
)


def test_ibevict_no_compression_when_short():
    cluster = IBEvictCluster(max_capacity_prompt=5)
    key = torch.randn(1, 2, 3, 8)
    query = torch.randn(1, 2, 3, 8)
    value = torch.randn(1, 2, 3, 8)

    key_out, value_out = cluster.update_kv(key, query, value)

    assert torch.equal(key_out, key)
    assert torch.equal(value_out, value)


def test_ibevict_compression_shape():
    cluster = IBEvictCluster(max_capacity_prompt=5)
    key = torch.randn(1, 2, 10, 8)
    query = torch.randn(1, 2, 10, 8)
    value = torch.randn(1, 2, 10, 8)

    key_out, value_out = cluster.update_kv(key, query, value)

    assert key_out.shape == (1, 2, 5, 8)
    assert value_out.shape == (1, 2, 5, 8)


def test_ibevict_keeps_kv_head_count_when_query_has_more_heads():
    cluster = IBEvictCluster(max_capacity_prompt=2)
    key = torch.randn(1, 1, 4, 8)
    query = torch.randn(1, 2, 4, 8)
    value = torch.randn(1, 1, 4, 8)

    key_out, value_out = cluster.update_kv(key, query, value, num_key_value_groups=2)

    assert key_out.shape == (1, 1, 2, 8)
    assert value_out.shape == (1, 1, 2, 8)


def test_ibevict_ema_smoothing_preserves_prior_scores():
    cluster = IBEvictCluster(max_capacity_prompt=1, gamma=0.9, alpha=1.0)
    key = torch.tensor([[[[10.0, 0.0], [0.0, 10.0], [0.0, 1.0]]]])
    value = torch.randn(1, 1, 3, 2)
    query_first = torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]]])
    query_second = torch.tensor([[[[-1.0, 0.0], [0.0, 3.0], [0.0, 1.0]]]])

    key_first, _ = cluster.update_kv(key, query_first, value)
    first_scores = cluster.smoothed_scores.clone()
    key_second, _ = cluster.update_kv(key, query_second, value)

    assert cluster.smoothed_scores is not None
    assert cluster.smoothed_scores.shape == (1, 1, 3)
    assert not torch.equal(cluster.smoothed_scores, first_scores)
    assert torch.equal(key_first, key_second)


def test_ibevict_alpha_control_selects_semantic_or_structural_signal():
    key = torch.tensor([[[[10.0, 0.0], [0.0, 10.0], [0.0, 1.0]]]])
    query = torch.tensor([[[[10.0, 0.0], [10.0, 0.0], [10.0, 0.0]]]])
    value = torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]])

    semantic_cluster = IBEvictCluster(max_capacity_prompt=1, alpha=1.0)
    key_semantic, _ = semantic_cluster.update_kv(key, query, value)

    structural_cluster = IBEvictCluster(max_capacity_prompt=1, alpha=0.0, structural_mode="value_cosine")
    key_structural, _ = structural_cluster.update_kv(key, query, value)

    assert torch.equal(key_semantic[0, 0, 0], key[0, 0, 0])
    assert torch.equal(key_structural[0, 0, 0], key[0, 0, 2])


def test_ibevict_rank_fusion_avoids_raw_score_scale_coupling():
    key = torch.tensor([[[[10.0, 0.0], [0.0, 10.0], [0.0, 1.0]]]])
    query = torch.tensor([[[[10.0, 0.0], [10.0, 0.0], [10.0, 0.0]]]])
    value = torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]])

    semantic_heavy = IBEvictCluster(max_capacity_prompt=1, alpha=0.7, structural_mode="value_cosine")
    structural_heavy = IBEvictCluster(max_capacity_prompt=1, alpha=0.3, structural_mode="value_cosine")

    key_semantic, _ = semantic_heavy.update_kv(key, query, value)
    key_structural, _ = structural_heavy.update_kv(key, query, value)

    assert torch.equal(key_semantic[0, 0, 0], key[0, 0, 0])
    assert torch.equal(key_structural[0, 0, 0], key[0, 0, 2])


def test_ibevict_query_top1_structural_signal_counts_query_winners():
    cluster = IBEvictCluster(max_capacity_prompt=1, alpha=0.0, structural_mode="query_top1")
    key = torch.tensor([[[[1.0, 0.0], [0.0, 10.0], [0.0, 9.0]]]])
    query = torch.tensor([[[[1.0, 0.0], [0.0, 10.0], [0.0, 10.0]]]])
    value = torch.randn(1, 1, 3, 2)

    key_out, _ = cluster.update_kv(key, query, value)

    assert torch.equal(key_out[0, 0, 0], key[0, 0, 1])


def test_ibevict_hybrid_structural_mode_combines_diversity_signals():
    cluster = IBEvictCluster(max_capacity_prompt=1, alpha=0.0, structural_mode="hybrid")
    key = torch.tensor([[[[1.0, 0.0], [0.0, 10.0], [0.0, 9.0]]]])
    query = torch.tensor([[[[1.0, 0.0], [0.0, 10.0], [0.0, 10.0]]]])
    value = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]]])

    key_out, _ = cluster.update_kv(key, query, value)

    assert key_out.shape == (1, 1, 1, 2)


def test_score_aware_value_nms_penalizes_redundant_high_score_tokens():
    scores = torch.tensor([[[1.0, 0.95, 0.8]]])
    value = torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]])

    indices = _score_aware_value_nms_indices(
        scores,
        value,
        k=2,
        recent_window=0,
        anchor_count=3,
        penalty=0.3,
    )

    assert torch.equal(indices, torch.tensor([[[0, 2]]]))


def test_leverage_rerank_penalizes_redundant_value_directions():
    scores = torch.tensor([[[1.0, 0.95, 0.8]]])
    value = torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]])

    reranked = _leverage_rerank_scores(scores, value)

    assert reranked[0, 0, 2] > reranked[0, 0, 1]


def test_capkv_fusion_keeps_capkv_rank_as_floor_with_small_ib_signal():
    capkv_scores = torch.tensor([[[1.0, 0.8, 0.0]]])
    ib_scores = torch.tensor([[[0.0, 0.8, 1.0]]])

    fused = _capkv_fusion_scores(capkv_scores, ib_scores, ib_weight=0.1)

    assert fused[0, 0, 0] > fused[0, 0, 2]
    assert fused[0, 0, 1] > fused[0, 0, 2]


def test_capkv_boundary_keeps_capkv_core_and_fills_boundary_with_ib():
    capkv_scores = torch.tensor([[[1.0, 0.9, 0.8, 0.1]]])
    ib_scores = torch.tensor([[[0.0, 0.1, 0.2, 1.0]]])

    indices = _capkv_boundary_indices(capkv_scores, ib_scores, k=2, recent_window=0, ib_fraction=0.5)

    assert torch.equal(indices, torch.tensor([[[0, 3]]]))


def test_ibevict_semantic_scores_use_all_prefill_queries_not_recent_tail_only():
    cluster = IBEvictCluster(max_capacity_prompt=2, alpha=1.0, recent_window=1)
    key = torch.tensor([[[[10.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 10.0]]]])
    query = torch.tensor([[[[10.0, 0.0], [10.0, 0.0], [10.0, 0.0], [0.0, 10.0]]]])
    value = key.clone()

    key_out, _ = cluster.update_kv(key, query, value)

    assert torch.equal(key_out[0, 0, 0], key[0, 0, 0])
    assert torch.equal(key_out[0, 0, 1], key[0, 0, 3])


def test_ibevict_layerwise_smoothing_can_carry_prior_layer_importance():
    memory = {0: torch.tensor([[[0.0, 0.0, 1.0]]])}
    cluster = IBEvictCluster(
        max_capacity_prompt=1,
        gamma=0.9,
        alpha=1.0,
        layer_idx=1,
        layer_score_memory=memory,
    )
    key = torch.tensor([[[[1.0, 0.0], [0.0, 2.0], [0.0, 10.0]]]])
    query = torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]]])
    value = torch.randn(1, 1, 3, 2)

    key_out, _ = cluster.update_kv(key, query, value)

    assert torch.equal(key_out[0, 0, 0], key[0, 0, 2])
    assert 1 in memory


def test_ibevict_force_keeps_recent_window_when_budget_allows():
    cluster = IBEvictCluster(max_capacity_prompt=4, recent_window=2, alpha=1.0)
    key = torch.tensor([[[[10.0], [9.0], [8.0], [7.0], [6.0], [5.0], [-100.0], [-100.0]]]])
    query = torch.ones_like(key)
    value = key.clone()

    key_out, _ = cluster.update_kv(key, query, value)

    assert torch.equal(key_out[0, 0, -2:, 0], torch.tensor([-100.0, -100.0]))


def test_ibevict_no_nan_with_realistic_head_dim():
    torch.manual_seed(0)
    cluster = IBEvictCluster(max_capacity_prompt=5)
    key = torch.randn(1, 4, 100, 128)
    query = torch.randn(1, 4, 100, 128)
    value = torch.randn(1, 4, 100, 128)

    key_out, value_out = cluster.update_kv(key, query, value)

    assert not torch.isnan(key_out).any()
    assert not torch.isnan(value_out).any()


def test_ibevict_reset_clears_ema_state_and_updates_params():
    cluster = IBEvictCluster(max_capacity_prompt=2, gamma=0.5, alpha=0.5)
    key = torch.randn(1, 1, 4, 8)
    query = torch.randn(1, 1, 4, 8)
    value = torch.randn(1, 1, 4, 8)
    cluster.update_kv(key, query, value)

    cluster.reset(
        max_capacity_prompt=3,
        tau=1.2,
        gamma=0.7,
        alpha=0.2,
        recent_window=1,
        diversity_anchor_count=8,
        structural_mode="query_top1",
        selection_mode="value_nms",
        rerank_anchor_count=16,
        rerank_penalty=0.4,
    )

    assert cluster.max_capacity_prompt == 3
    assert cluster.tau == 1.2
    assert cluster.gamma == 0.7
    assert cluster.alpha == 0.2
    assert cluster.recent_window == 1
    assert cluster.diversity_anchor_count == 8
    assert cluster.structural_mode == "query_top1"
    assert cluster.selection_mode == "value_nms"
    assert cluster.rerank_anchor_count == 16
    assert cluster.rerank_penalty == 0.4
    assert cluster.smoothed_scores is None
