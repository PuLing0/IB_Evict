import torch

from ib_evict.capkv import CapKVCluster, _solve_info_matrix


def test_capkv_no_compression_when_short():
    cluster = CapKVCluster(max_capacity_prompt=5)
    key = torch.randn(1, 2, 3, 8)
    query = torch.randn(1, 2, 3, 8)
    value = torch.randn(1, 2, 3, 8)

    key_out, value_out = cluster.update_kv(key, query, value)

    assert key_out.shape == key.shape
    assert value_out.shape == value.shape
    assert torch.equal(key_out, key)
    assert torch.equal(value_out, value)


def test_capkv_compression_shape():
    cluster = CapKVCluster(max_capacity_prompt=5)
    key = torch.randn(1, 2, 10, 8)
    query = torch.randn(1, 2, 10, 8)
    value = torch.randn(1, 2, 10, 8)

    key_out, value_out = cluster.update_kv(key, query, value)

    assert key_out.shape == (1, 2, 5, 8)
    assert value_out.shape == (1, 2, 5, 8)


def test_capkv_no_nan_with_realistic_head_dim():
    torch.manual_seed(0)
    cluster = CapKVCluster(max_capacity_prompt=5, eps=1e-4)
    key = torch.randn(1, 4, 100, 128)
    query = torch.randn(1, 4, 100, 128)
    value = torch.randn(1, 4, 100, 128)

    key_out, value_out = cluster.update_kv(key, query, value)

    assert not torch.isnan(key_out).any()
    assert not torch.isnan(value_out).any()


def test_capkv_query_aligned_token_wins_with_high_tau():
    cluster = CapKVCluster(max_capacity_prompt=1, tau=100.0)
    key = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    query = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    value = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])

    key_out, _ = cluster.update_kv(key, query, value)

    assert torch.equal(key_out[0, 0, 0], key[0, 0, 0])


def test_capkv_deterministic_for_same_input():
    torch.manual_seed(42)
    cluster = CapKVCluster(max_capacity_prompt=5)
    key = torch.randn(1, 2, 10, 8)
    query = torch.randn(1, 2, 10, 8)
    value = torch.randn(1, 2, 10, 8)

    key_1, value_1 = cluster.update_kv(key, query, value)
    key_2, value_2 = cluster.update_kv(key, query, value)

    assert torch.equal(key_1, key_2)
    assert torch.equal(value_1, value_2)


def test_capkv_keeps_kv_head_count_when_query_has_more_heads():
    cluster = CapKVCluster(max_capacity_prompt=2)
    key = torch.randn(1, 1, 4, 8)
    query = torch.randn(1, 2, 4, 8)
    value = torch.randn(1, 1, 4, 8)

    key_out, value_out = cluster.update_kv(key, query, value, num_key_value_groups=2)

    assert key_out.shape == (1, 1, 2, 8)
    assert value_out.shape == (1, 1, 2, 8)


def test_capkv_force_keeps_recent_window_when_budget_allows():
    cluster = CapKVCluster(max_capacity_prompt=4, recent_window=2, tau=10.0)
    token_ids = torch.arange(8, dtype=torch.float32).view(1, 1, 8, 1)
    key = torch.cat([token_ids, torch.zeros_like(token_ids)], dim=-1)
    value = key.clone()
    query = torch.zeros_like(key)
    query[:, :, :6, 0] = 1.0

    key_out, _ = cluster.update_kv(key, query, value)

    assert torch.equal(key_out[0, 0, -2:, 0], torch.tensor([6.0, 7.0]))


def test_capkv_reset_updates_recent_window():
    cluster = CapKVCluster(max_capacity_prompt=4, recent_window=2)

    cluster.reset(max_capacity_prompt=5, tau=3.0, recent_window=1)

    assert cluster.max_capacity_prompt == 5
    assert cluster.tau == 3.0
    assert cluster.recent_window == 1


def test_capkv_solver_falls_back_for_singular_matrix():
    info_matrix = torch.zeros(1, 1, 2, 2)
    rhs = torch.eye(2).reshape(1, 1, 2, 2)

    solved = _solve_info_matrix(info_matrix, rhs)

    assert solved.shape == rhs.shape
    assert not torch.isnan(solved).any()
