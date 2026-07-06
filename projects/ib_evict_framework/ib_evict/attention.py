"""Instance-level attention monkeypatch for lightweight KV eviction."""

from __future__ import annotations

import importlib
import types
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F

from .capkv import CapKVCluster
from .ibevict import IBEvictCluster
from .utils import repeat_kv


def apply_patch(model: Any, method: str, max_capacity_prompt: int = -1, **kwargs: Any) -> None:
    """
    Attach eviction clusters to every attention layer and replace its forward method.

    Args:
        model: HuggingFace causal LM instance.
        method: one of "fullkv", "capkv", or "ibevict".
        max_capacity_prompt: per-layer cache budget. -1 disables compression.
        **kwargs: algorithm-specific parameters such as tau, gamma, alpha.
    """
    method = method.lower()
    if method not in {"fullkv", "capkv", "ibevict"}:
        raise ValueError(f"Unsupported KV eviction method: {method}")

    arch = _detect_arch(model)
    forward = _make_attention_forward(arch)
    layer_score_memory: dict[int, torch.Tensor] = {}

    for layer_idx, attention in enumerate(_iter_self_attn_modules(model)):
        if not hasattr(attention, "_ib_evict_original_forward"):
            attention._ib_evict_original_forward = attention.forward

        if method == "fullkv":
            attention.forward = attention._ib_evict_original_forward
            if hasattr(attention, "kv_cluster"):
                delattr(attention, "kv_cluster")
            continue

        attention.layer_idx = getattr(attention, "layer_idx", layer_idx)
        attention.kv_cluster = _make_cluster(method, max_capacity_prompt, kwargs, layer_idx, layer_score_memory)
        attention.forward = types.MethodType(forward, attention)

    if hasattr(model.config, "_attn_implementation"):
        model.config._attn_implementation = "sdpa"


def _make_cluster(
    method: str,
    max_capacity_prompt: int,
    kwargs: dict[str, Any],
    layer_idx: int | None = None,
    layer_score_memory: dict[int, torch.Tensor] | None = None,
):
    if method == "capkv":
        return CapKVCluster(
            max_capacity_prompt=max_capacity_prompt,
            tau=kwargs.get("tau", 1.0),
            eps=kwargs.get("eps", 1e-6),
            recent_window=kwargs.get("recent_window", 32),
        )
    if method == "ibevict":
        return IBEvictCluster(
            max_capacity_prompt=max_capacity_prompt,
            tau=kwargs.get("tau", 1.0),
            gamma=kwargs.get("gamma", 0.9),
            alpha=kwargs.get("alpha", 0.7),
            recent_window=kwargs.get("recent_window", 32),
            diversity_anchor_count=kwargs.get("diversity_anchor_count", 512),
            structural_mode=kwargs.get("structural_mode", "query_top1"),
            selection_mode=kwargs.get("selection_mode", "topk"),
            rerank_anchor_count=kwargs.get("rerank_anchor_count", 128),
            rerank_penalty=kwargs.get("rerank_penalty", 0.2),
            layer_idx=layer_idx,
            layer_score_memory=layer_score_memory,
        )
    raise ValueError(f"Unsupported KV eviction method: {method}")


def _make_attention_forward(arch: str):
    modeling_module = _get_modeling_module(arch)
    apply_rotary_pos_emb = getattr(modeling_module, "apply_rotary_pos_emb")

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any | None = None,
        past_key_value: Any | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        input_shape = hidden_states.shape[:-1]
        query_states, key_states, value_states = _project_qkv(self, hidden_states, input_shape)

        if position_embeddings is None:
            raise ValueError("position_embeddings must be provided by the model for patched attention")
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        cache = past_key_values if past_key_values is not None else past_key_value
        query_len = hidden_states.shape[-2]
        cache_len = _cache_seq_len(cache, getattr(self, "layer_idx", 0))

        if cache is not None:
            if query_len > 1 and cache_len == 0 and hasattr(self, "kv_cluster"):
                cache_key_states, cache_value_states = self.kv_cluster.update_kv(
                    key_states,
                    query_states,
                    value_states,
                    attention_mask,
                    num_key_value_groups=getattr(self, "num_key_value_groups", 1),
                )
                _update_cache(cache, cache_key_states, cache_value_states, self, kwargs)
            else:
                key_states, value_states = _update_cache(cache, key_states, value_states, self, kwargs)

        key_states = repeat_kv(key_states, getattr(self, "num_key_value_groups", 1))
        value_states = repeat_kv(value_states, getattr(self, "num_key_value_groups", 1))

        causal_mask = _prepare_attention_mask(attention_mask, query_len, key_states.shape[-2])
        dropout_p = getattr(self, "attention_dropout", 0.0) if self.training else 0.0
        is_causal = bool(query_len > 1 and causal_mask is None)

        if query_states.device.type == "cuda" and causal_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=dropout_p,
            scale=getattr(self, "scaling", None),
            is_causal=is_causal,
        )
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(*input_shape, -1)
        return self.o_proj(attn_output), None

    return forward


def _project_qkv(
    attention: Any,
    hidden_states: torch.Tensor,
    input_shape: torch.Size,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden_shape = (*input_shape, -1, attention.head_dim)

    query_states = attention.q_proj(hidden_states).view(hidden_shape)
    key_states = attention.k_proj(hidden_states).view(hidden_shape)
    value_states = attention.v_proj(hidden_states).view(hidden_shape)

    if hasattr(attention, "q_norm"):
        query_states = attention.q_norm(query_states)
    if hasattr(attention, "k_norm"):
        key_states = attention.k_norm(key_states)

    return (
        query_states.transpose(1, 2),
        key_states.transpose(1, 2),
        value_states.transpose(1, 2),
    )


def _update_cache(
    cache: Any,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention: Any,
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    cache_kwargs = {}
    if "cache_position" in kwargs:
        cache_kwargs["cache_position"] = kwargs["cache_position"]
    return cache.update(key_states, value_states, attention.layer_idx, **cache_kwargs)


def _prepare_attention_mask(
    attention_mask: torch.Tensor | None,
    query_len: int,
    key_len: int,
) -> torch.Tensor | None:
    if attention_mask is None:
        return None
    if attention_mask.dim() == 4:
        if attention_mask.shape[-1] == key_len:
            return attention_mask
        if query_len == 1:
            return None
        if attention_mask.shape[-1] > key_len:
            return attention_mask[..., :key_len]
    return attention_mask


def _cache_seq_len(cache: Any | None, layer_idx: int) -> int:
    if cache is None or not hasattr(cache, "get_seq_length"):
        return 0
    try:
        return int(cache.get_seq_length(layer_idx))
    except TypeError:
        return int(cache.get_seq_length())
    except Exception:
        return 0


def _detect_arch(model: Any) -> str:
    model_type = getattr(model.config, "model_type", "").lower()
    if model_type in {"qwen3", "llama", "mistral"}:
        return model_type
    raise ValueError(f"Unsupported architecture: {model_type}")


def _get_attention_classes(arch: str) -> tuple[type, ...]:
    module = _get_modeling_module(arch)
    prefix = {"qwen3": "Qwen3", "llama": "Llama", "mistral": "Mistral"}[arch]
    class_names = (
        f"{prefix}Attention",
        f"{prefix}SdpaAttention",
    )
    classes = tuple(getattr(module, name) for name in class_names if hasattr(module, name))
    if not classes:
        raise ValueError(f"No attention classes found for architecture: {arch}")
    return classes


def _get_modeling_module(arch: str):
    module_name = {
        "qwen3": "transformers.models.qwen3.modeling_qwen3",
        "llama": "transformers.models.llama.modeling_llama",
        "mistral": "transformers.models.mistral.modeling_mistral",
    }.get(arch)
    if module_name is None:
        raise ValueError(f"Unknown architecture: {arch}")
    return importlib.import_module(module_name)


def _iter_self_attn_modules(model: Any) -> Iterable[Any]:
    base_model = getattr(model, "model", model)
    layers = getattr(base_model, "layers", None)
    if layers is None:
        raise ValueError("Model does not expose model.layers")
    for layer in layers:
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            raise ValueError("A model layer does not expose self_attn")
        yield attention
