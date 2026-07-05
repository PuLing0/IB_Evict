import torch

from ib_evict.utils import gather_by_token_indices, repeat_kv, sorted_topk_indices


def test_repeat_kv_returns_same_tensor_when_rep_is_one():
    hidden = torch.randn(2, 3, 4, 5)

    out = repeat_kv(hidden, 1)

    assert out.data_ptr() == hidden.data_ptr()
    assert torch.equal(out, hidden)


def test_repeat_kv_expands_each_kv_head_contiguously():
    hidden = torch.arange(2 * 2 * 3 * 1).reshape(2, 2, 3, 1)

    out = repeat_kv(hidden, 3)

    assert out.shape == (2, 6, 3, 1)
    assert torch.equal(out[:, 0], hidden[:, 0])
    assert torch.equal(out[:, 1], hidden[:, 0])
    assert torch.equal(out[:, 2], hidden[:, 0])
    assert torch.equal(out[:, 3], hidden[:, 1])
    assert torch.equal(out[:, 4], hidden[:, 1])
    assert torch.equal(out[:, 5], hidden[:, 1])


def test_sorted_topk_indices_preserves_sequence_order_after_topk():
    scores = torch.tensor([[[0.2, 0.9, 0.1, 0.7]]])

    indices = sorted_topk_indices(scores, 2)

    assert torch.equal(indices, torch.tensor([[[1, 3]]]))


def test_gather_by_token_indices_selects_same_positions_for_key_and_value():
    key = torch.arange(1 * 2 * 4 * 1).reshape(1, 2, 4, 1)
    value = key + 100
    indices = torch.tensor([[[0, 3], [1, 2]]])

    key_out, value_out = gather_by_token_indices(key, value, indices)

    assert torch.equal(key_out, torch.tensor([[[[0], [3]], [[5], [6]]]]))
    assert torch.equal(value_out, key_out + 100)
