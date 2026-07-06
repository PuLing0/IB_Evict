import torch
from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM

from ib_evict.attention import _detect_arch, _get_attention_classes, apply_patch
from ib_evict.capkv import CapKVCluster
from ib_evict.ibevict import IBEvictCluster


def make_tiny_qwen3(num_layers=2):
    config = Qwen3Config(
        vocab_size=100,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        attention_dropout=0.0,
    )
    model = Qwen3ForCausalLM(config)
    model.eval()
    return model


def test_detect_arch_and_attention_classes_for_qwen3():
    model = make_tiny_qwen3()

    assert _detect_arch(model) == "qwen3"
    class_names = {cls.__name__ for cls in _get_attention_classes("qwen3")}
    assert "Qwen3Attention" in class_names
    assert "Qwen3FlashAttention2" not in class_names


def test_apply_patch_fullkv_keeps_cache_uncompressed():
    model = make_tiny_qwen3(num_layers=1)
    input_ids = torch.randint(0, model.config.vocab_size, (1, 10))

    apply_patch(model, "fullkv", max_capacity_prompt=-1)
    with torch.no_grad():
        outputs = model(input_ids, use_cache=True)

    assert outputs.logits.shape == (1, 10, model.config.vocab_size)
    assert outputs.past_key_values.get_seq_length(0) == 10
    assert not hasattr(model.model.layers[0].self_attn, "kv_cluster")


def test_apply_patch_capkv_shrinks_prefill_cache():
    model = make_tiny_qwen3(num_layers=1)
    input_ids = torch.randint(0, model.config.vocab_size, (1, 10))

    apply_patch(model, "capkv", max_capacity_prompt=4, tau=2.0)
    with torch.no_grad():
        outputs = model(input_ids, use_cache=True)

    attention = model.model.layers[0].self_attn
    assert isinstance(attention.kv_cluster, CapKVCluster)
    assert outputs.logits.shape == (1, 10, model.config.vocab_size)
    assert outputs.past_key_values.get_seq_length(0) == 4
    assert outputs.past_key_values.layers[0].keys.shape[1] == model.config.num_key_value_heads


def test_apply_patch_ibevict_shrinks_prefill_cache():
    model = make_tiny_qwen3(num_layers=1)
    input_ids = torch.randint(0, model.config.vocab_size, (1, 10))

    apply_patch(
        model,
        "ibevict",
        max_capacity_prompt=4,
        tau=1.3,
        gamma=0.8,
        alpha=0.5,
        diversity_anchor_count=64,
        structural_mode="query_top1",
        selection_mode="value_nms",
        rerank_anchor_count=32,
        rerank_penalty=0.25,
    )
    with torch.no_grad():
        outputs = model(input_ids, use_cache=True)

    attention = model.model.layers[0].self_attn
    assert isinstance(attention.kv_cluster, IBEvictCluster)
    assert attention.kv_cluster.tau == 1.3
    assert attention.kv_cluster.diversity_anchor_count == 64
    assert attention.kv_cluster.structural_mode == "query_top1"
    assert attention.kv_cluster.selection_mode == "value_nms"
    assert attention.kv_cluster.rerank_anchor_count == 32
    assert attention.kv_cluster.rerank_penalty == 0.25
    assert outputs.logits.shape == (1, 10, model.config.vocab_size)
    assert outputs.past_key_values.get_seq_length(0) == 4
    assert outputs.past_key_values.layers[0].keys.shape[1] == model.config.num_key_value_heads


def test_generate_continues_after_prefill_cache_eviction():
    model = make_tiny_qwen3(num_layers=1)
    input_ids = torch.randint(1, model.config.vocab_size - 1, (1, 10))

    apply_patch(model, "capkv", max_capacity_prompt=4)
    with torch.no_grad():
        output_ids = model.generate(input_ids=input_ids, max_new_tokens=3, do_sample=False)

    assert output_ids.shape == (1, 13)


def test_fullkv_restores_original_forward_after_eviction_patch():
    model = make_tiny_qwen3(num_layers=1)
    original_forward = model.model.layers[0].self_attn.forward
    input_ids = torch.randint(0, model.config.vocab_size, (1, 10))

    apply_patch(model, "capkv", max_capacity_prompt=4)
    apply_patch(model, "fullkv", max_capacity_prompt=-1)
    with torch.no_grad():
        outputs = model(input_ids, use_cache=True)

    attention = model.model.layers[0].self_attn
    assert attention.forward == original_forward
    assert not hasattr(attention, "kv_cluster")
    assert outputs.past_key_values.get_seq_length(0) == 10
