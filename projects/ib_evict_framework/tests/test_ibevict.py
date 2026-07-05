import torch

from ib_evict.ibevict import IBEvictCluster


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


def test_ibevict_alpha_control_selects_semantic_or_capacity_signal():
    key = torch.tensor([[[[1.0, 0.0], [0.0, 10.0]]]])
    query = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    value = torch.randn(1, 1, 2, 2)

    semantic_cluster = IBEvictCluster(max_capacity_prompt=1, alpha=1.0)
    key_semantic, _ = semantic_cluster.update_kv(key, query, value)

    assert torch.equal(key_semantic[0, 0, 0], key[0, 0, 0])

    tied_key = torch.ones(1, 1, 2, 2)
    tied_query = torch.ones(1, 1, 2, 2)
    capacity_value = torch.tensor([[[[1.0, 0.0], [100.0, 0.0]]]])
    capacity_cluster = IBEvictCluster(max_capacity_prompt=1, alpha=0.0)
    _, value_capacity = capacity_cluster.update_kv(tied_key, tied_query, capacity_value)

    assert torch.equal(value_capacity[0, 0, 0], capacity_value[0, 0, 1])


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

    cluster.reset(max_capacity_prompt=3, gamma=0.7, alpha=0.2, recent_window=1)

    assert cluster.max_capacity_prompt == 3
    assert cluster.gamma == 0.7
    assert cluster.alpha == 0.2
    assert cluster.recent_window == 1
    assert cluster.smoothed_scores is None
