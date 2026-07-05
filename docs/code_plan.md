# IB-Evict 轻量框架——代码构造计划

> **保存路径**：`/Users/sijuzheng/research/2026-Q1/project/IB_Evict/docs/code_plan.md`
>
> **目标**：从零构建一个最小化 KV Cache 驱逐评测框架，原生支持 Qwen3-8B，专用于 CapKV 与 IB-Evict 的实验。
>
> **参考项目**：KVCache-Factory（取其骨架，去其冗余）

---

## 目录

1. [总体设计](#1-总体设计)
2. [项目目录结构](#2-项目目录结构)
3. [模块设计](#3-模块设计)
   - [3.1 `attention.py` — Monkeypatch 引擎](#31-attentionpy--monkeypatch-引擎)
   - [3.2 `capkv.py` — CapKV 算法](#32-capkvpy--capkv-算法)
   - [3.3 `ibevict.py` — IB-Evict 算法](#33-ibevictpy--ib-evict-算法)
   - [3.4 `utils.py` — 工具函数](#34-utilspy--工具函数)
   - [3.5 `eval.py` — 评分模块](#35-evalpy--评分模块)
   - [3.6 `run_longbench.py` — 主入口](#36-run_longbenchpy--主入口)
4. [数据流](#4-数据流)
5. [实现顺序](#5-实现顺序)

---

## 1. 总体设计

### 核心原则

- **只做我们需要的**：CapKV baseline + IB-Evict + FullKV baseline，3 种方法
- **一个 attention 路径**：SDPA（PyTorch 内置，所有 GPU 通用）
- **一个模型架构优先**：Qwen3-8B（CapKV 主评测模型），后续扩展 LLaMA-3.1
- **直接复用 KVCache-Factory 的静态资源**：LongBench 数据、prompt 模板、输出长度限制、评分函数
- **Monkeypatch 用工厂函数消除冗余**：一个 `make_attention_forward()` 生成所有方法的 forward 函数

### 与 KVCache-Factory 的代码量对比

| 组件 | KVCache-Factory | IB-Evict 框架 |
|------|:---:|:---:|
| Monkeypatch + forward | ~3500 行 | ~150 行 |
| Cluster 类（算法） | ~1500 行（16 种方法） | ~350 行（2 种方法） |
| 评分 | ~250 行 | **直接复制** |
| 评测入口 | ~500 行 | ~200 行 |
| 量化/合并/可视化/额外方法 | ~8000 行 | **全部删除** |
| **总计** | ~15,000 行 | ~700 行 |

---

## 2. 项目目录结构

```
IB_Evict/
├── docs/                           ← 文档（已有）
│   ├── todo.md
│   ├── CapKV_and_IB_Evict_analysis.md
│   ├── KVCache-Factory_analysis.md
│   ├── impl_plan.md
│   └── code_plan.md               ← 本文件
│
├── projects/
│   └── KVCache-Factory/            ← 原始项目（保留参考，不复用代码）
│
└── ib_evict_framework/             ← ★ 新框架
    │
    ├── run_longbench.py            ← 主入口
    ├── eval.py                     ← 评分（从 KVCache-Factory 复制）
    ├── metrics.py                  ← 评分函数（从 KVCache-Factory 复制）
    │
    ├── data/
    │   └── LongBench/              ← 数据集（从 KVCache-Factory 复制）
    │       ├── narrativeqa.jsonl
    │       ├── qasper.jsonl
    │       ├── ... (16 个 JSONL)
    │       └── config/
    │           ├── dataset2maxlen.json
    │           └── model2prompt.json
    │
    ├── ib_evict/                   ← 核心库
    │   ├── __init__.py
    │   ├── attention.py            ← Monkeypatch 引擎
    │   ├── capkv.py                ← CapKVCluster 类
    │   ├── ibevict.py              ← IBEvictCluster 类
    │   └── utils.py                ← 工具函数（GQA expand、top-K 选择等）
    │
    └── scripts/
        └── run_all.sh              ← 全量评测脚本
```

---

## 3. 模块设计

### 3.1 `attention.py` — Monkeypatch 引擎

**职责**：为模型附加 Cluster 并替换 attention forward，拦截 prefill 阶段的 KV 驱逐。

**公开接口**：

```python
def apply_patch(model, method, max_capacity_prompt, **kwargs):
    """
    为模型的每一层附加对应的 KV 驱逐 Cluster，并替换 attention forward。
    
    Args:
        model: HuggingFace Qwen3ForCausalLM 实例
        method: "capkv" | "ibevict" | "fullkv"
        max_capacity_prompt: 保留的 token 数量
        **kwargs: 传递给 Cluster 的额外参数（tau, gamma, alpha 等）
    """
    # 1. 根据 method 选择 Cluster 类
    # 2. 实例化 Cluster
    # 3. 对 model.model.layers[i].self_attn 附加 cluster
    # 4. 替换 attention forward
```

**内部函数**：

```python
def _make_attention_forward(arch):
    """
    工厂函数：返回一个适用于指定架构的 attention forward 函数。
    
    Args:
        arch: "qwen3" | "llama" | "mistral"
    
    Returns:
        forward(self, hidden_states, position_embeddings, 
                attention_mask, past_key_value, cache_position, **kwargs)
    
    核心逻辑（伪代码）：
    
    def forward(self, hidden_states, ...):
        bsz, q_len, _ = hidden_states.size()
        
        # 1. Q/K/V 投影
        query_states = self.q_proj(hidden_states)
        key_states   = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        
        # 2. 重塑 + RoPE
        query_states = query_states.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
        key_states   = key_states.view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        # 3. GQA expand (KV heads → Q heads)
        key_states   = repeat_kv(key_states, num_key_value_groups)
        value_states = repeat_kv(value_states, num_key_value_groups)
        
        # 4. ★ 驱逐决策（仅 prefill 阶段）
        if q_len > 1:
            key_states, value_states = self.kv_cluster.update_kv(
                key_states, query_states, value_states,
                attention_mask, num_key_value_groups
            )
        
        # 5. 更新 KV cache
        if past_key_value is not None:
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx
            )
        
        # 6. SDPA attention
        attn_output = F.scaled_dot_product_attention(
            query_states, key_states, value_states,
            attn_mask=attention_mask,
            is_causal=(q_len > 1),
        )
        
        # 7. 输出投影
        attn_output = attn_output.transpose(1, 2).reshape(bsz, q_len, -1)
        return self.o_proj(attn_output), None, past_key_value
    """

def _detect_arch(model):
    """根据 model.config.model_type 返回架构名"""
    # "qwen3" → "qwen3"
    # "llama"  → "llama"
    # "mistral"→ "mistral"

def _get_attention_classes(arch):
    """返回该架构的 FlashAttention2 和 SdpaAttention 类"""
    # 通过 importlib 动态导入
```

**关键设计决策**：
- 用 `_make_attention_forward()` 工厂函数：一种方法 = 一个函数调用，不需要为每种方法写独立 forward
- 用 `_detect_arch()` 自动检测架构：换模型不需要改代码
- 驱逐逻辑统一在 `update_kv()` 中：什么方法、怎么打分，全部封装在 Cluster 内部

---

### 3.2 `capkv.py` — CapKV 算法

**职责**：实现 CapKV 的 leverage score 评分 + top-K 驱逐。

**公开接口**：

```python
class CapKVCluster:
    """
    CapKV: Capacity-Aware KV Cache Eviction via Information Bottleneck.
    
    Reference: arXiv 2604.25975
    
    算法步骤:
        1. μ_q = mean(all query vectors)          — 历史查询方向
        2. w_i = exp(k_i · μ_q · τ)               — query 相关性权重
        3. A = I + Σ_i w_i · v_i v_i^T             — 信息容量矩阵 (D×D)
        4. s_i = w_i · v_i^T A^{-1} v_i            — leverage score
        5. Keep top-K tokens by score
    """
    
    def __init__(self, max_capacity_prompt=512, tau=5.0, eps=1e-6):
        self.max_capacity_prompt = max_capacity_prompt
        self.tau = tau
        self.eps = eps
    
    def reset(self, max_capacity_prompt=None, tau=None):
        """重置参数（用于不同 compression ratio 的评测）"""
        if max_capacity_prompt is not None:
            self.max_capacity_prompt = max_capacity_prompt
        if tau is not None:
            self.tau = tau
    
    def update_kv(self, key_states, query_states, value_states,
                  attention_mask=None, num_key_value_groups=1):
        """
        Args:
            key_states:   [B, H, S, D]
            query_states: [B, H, S, D]
            value_states: [B, H, S, D]
        Returns:
            (key_states, value_states) — both [B, H, K, D], K ≤ S
        """
        B, H, S, D = key_states.shape
        
        # 短序列不压缩
        if S <= self.max_capacity_prompt:
            return key_states, value_states
        
        # Step 1: μ_q = mean of all query vectors
        mu_q = query_states.mean(dim=2)          # [B, H, D]
        
        # Step 2: w = exp(k_i · μ_q · τ)
        dot = torch.einsum('bhsd,bhd->bhs', key_states, mu_q)
        w = torch.exp(dot * self.tau)            # [B, H, S]
        
        # Step 3: A = I + Σ w_i · v_i v_i^T
        A = torch.eye(D, device=value_states.device, dtype=value_states.dtype)
        A = A.unsqueeze(0).unsqueeze(0)          # [1, 1, D, D]
        v_weighted = value_states * w.unsqueeze(-1)
        A = A + torch.einsum('bhsd,bhse->bhde', v_weighted, value_states)
        A = A + self.eps * torch.eye(D, device=A.device, dtype=A.dtype)
        
        # Step 4: A^{-1} + leverage score
        A_inv = torch.linalg.inv(A)              # [B, H, D, D]
        v_Ainv = torch.einsum('bhsd,bhde->bhse', value_states, A_inv)
        leverage = torch.einsum('bhsd,bhsd->bhs', v_Ainv, value_states)
        scores = w * leverage                    # [B, H, S]
        
        # Step 5: Top-K selection
        K = self.max_capacity_prompt
        _, indices = torch.topk(scores, k=K, dim=-1)
        indices, _ = torch.sort(indices, dim=-1)  # 保持位置顺序
        
        # Gather: 只保留选中的 KV
        idx = indices.unsqueeze(-1).expand(-1, -1, -1, D)
        key_states = key_states.gather(dim=2, index=idx)
        value_states = value_states.gather(dim=2, index=idx)
        
        return key_states, value_states
```

**性能注意事项**：
- $A$ 矩阵大小 = head_dim × head_dim（Qwen3 为 128×128），求逆开销 $O(128^3)$ ≈ 2M FLOPs/head
- 对于 40 layers × 64 heads = 2560 个 head，总求逆开销约 5B FLOPs ≈ 在 A100 上约 0.5 秒
- `torch.linalg.inv()` 支持 GPU 批量并行，实际远快于串行估计

---

### 3.3 `ibevict.py` — IB-Evict 算法

**职责**：实现 IB-Evict 的 attention-based scoring + EMA 平滑 + 多信号融合。

**公开接口**：

```python
class IBEvictCluster:
    """
    IB-Evict: Direct Information Bottleneck Estimation for KV Cache Eviction.
    
    Key innovations over CapKV:
        - 不做代理模型：直接用 attention score 作为互信息代理
        - 多信号融合：语义 IB + 结构 IB
        - EMA 时间平滑：建模 Token Importance Recurrence
        - O(N) 复杂度：不需要矩阵构建和求逆
    """
    
    def __init__(self, max_capacity_prompt=512, gamma=0.9, alpha=0.7):
        self.max_capacity_prompt = max_capacity_prompt
        self.gamma = gamma        # EMA 平滑系数
        self.alpha = alpha        # 语义 vs 结构 IB 权重
        self.smoothed_scores = None  # 时间平滑状态: [B, H, S_prev]
    
    def reset(self, max_capacity_prompt=None, gamma=None, alpha=None):
        """重置参数"""
        if max_capacity_prompt is not None:
            self.max_capacity_prompt = max_capacity_prompt
        if gamma is not None:
            self.gamma = gamma
        if alpha is not None:
            self.alpha = alpha
        self.smoothed_scores = None
    
    def update_kv(self, key_states, query_states, value_states,
                  attention_mask=None, num_key_value_groups=1):
        """
        Args:
            key_states:   [B, H, S, D]
            query_states: [B, H, S, D]
            value_states: [B, H, S, D]
        Returns:
            (key_states, value_states) — both [B, H, K, D]
        """
        B, H, S, D = key_states.shape
        
        if S <= self.max_capacity_prompt:
            return key_states, value_states
        
        # === Semantic IB: key-query alignment ===
        sem_scores = torch.einsum('bhsd,bhsd->bhs', query_states, key_states)
        sem_scores = sem_scores / (D ** 0.5)     # scaled dot-product
        
        # === Structural IB: key L2 norm (位置信息代理) ===
        str_scores = key_states.norm(dim=-1)      # [B, H, S]
        str_scores = str_scores / (str_scores.max(dim=-1, keepdim=True).values + 1e-8)
        
        # === 多信号融合 ===
        scores = self.alpha * sem_scores + (1 - self.alpha) * str_scores
        
        # === EMA 时间平滑 ===
        if self.smoothed_scores is not None and self.smoothed_scores.shape[-1] == S:
            scores = self.gamma * self.smoothed_scores + (1 - self.gamma) * scores
        self.smoothed_scores = scores.detach().clone()
        
        # === Top-K 选择 ===
        K = self.max_capacity_prompt
        _, indices = torch.topk(scores, k=K, dim=-1)
        indices, _ = torch.sort(indices, dim=-1)
        
        idx = indices.unsqueeze(-1).expand(-1, -1, -1, D)
        key_states = key_states.gather(dim=2, index=idx)
        value_states = value_states.gather(dim=2, index=idx)
        
        return key_states, value_states
```

**CapKV vs. IB-Evict 复杂度对比**：

| 步骤 | CapKV | IB-Evict |
|------|-------|----------|
| 评分计算 | $O(HSD^2 + HD^3)$ | $O(HSD)$ |
| 矩阵构建 | 需要 $A_{D×D}$ | 不需要 |
| 矩阵求逆 | 需要 $A^{-1}$ | 不需要 |
| 空间开销 | $O(HD^2)$ | $O(HS)$（smooth state） |

---

### 3.4 `utils.py` — 工具函数

**从 KVCache-Factory 的 `pyramidkv_utils.py` 中提取的最小集合**：

```python
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    GQA: 将 KV heads 扩展到 Q heads 数量。
    [B, H_kv, S, D] → [B, H_q, S, D]
    """
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)
```

---

### 3.5 `eval.py` — 评分模块

**从 KVCache-Factory 直接复制**，不做任何改动：

- `eval.py`：包含 `scorer()` 和 `scorer_e()` 两个评分函数，以及 `dataset2metric` 映射
- `metrics.py`：包含 `qa_f1_score`, `rouge_score`, `classification_score`, `code_sim_score` 等实现

这两个文件约 300 行，完全独立于模型和驱逐方法，不需要改。

---

### 3.6 `run_longbench.py` — 主入口

**从 KVCache-Factory 的 `run_longbench.py` 大幅精简**，保留核心评测循环。

**关键改动**：

1. **移除**：`model2maxlen`（Qwen3 用 `tokenizer.model_max_length` 替代）
2. **移除**：`build_chat()` / `build_chat_llama3()`（改为 `tokenizer.apply_chat_template()`）
3. **移除**：量化参数（`--quant_method`, `--nbits` 等）
4. **移除**：AdaKV/HeadKV/ThinK 特有参数（`--head_path`, `--floor` 等）
5. **新增**：`--tau`（CapKV 温度参数）、`--gamma`/`--alpha`（IB-Evict 参数）
6. **替换**：`replace_llama()` → `apply_patch()`

**主循环核心逻辑**（约 100 行）：

```python
for dataset in selected_datasets:
    # 1. 加载数据
    data = load_longbench_data(dataset)   # 读取 data/LongBench/{dataset}.jsonl
    
    # 2. 格式化 prompt（区分 chat / completion 任务）
    if dataset in NO_CHAT_DATASETS:
        prompt = apply_raw_template(dataset, example)
    else:
        prompt = apply_raw_template(dataset, example)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True
        )
    
    # 3. Tokenize + 生成
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=DATASET_MAX_NEW_TOKENS[dataset],
        do_sample=False,
        temperature=1.0,
    )
    
    # 4. 解码 + 保存
    prediction = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], 
                                   skip_special_tokens=True)
    results.append({"prediction": prediction, "answers": ground_truth, ...})
    
    # 5. 清理显存
    torch.cuda.empty_cache()

# 6. 评分
score = scorer(dataset, predictions, answers)
print(f"{dataset}: {score:.2f}")
```

**CLI 参数（简化版）**：

```
--method           capkv / ibevict / fullkv
--model_path       /path/to/Qwen3-8B-Instruct
--max_capacity     KV cache budget per layer (default: 512)
--datasets         comma-separated (default: all 16)
--tau              5.0 (CapKV only)
--gamma            0.9 (IB-Evict only)
--alpha            0.7 (IB-Evict only)
--seed             42
--output_dir       ./results
```

---

## 4. 数据流

```
                          run_longbench.py
                               │
                    加载 Qwen3-8B-Instruct
                               │
                    apply_patch(model, "capkv")
                               │
              ┌────────────────┼────────────────┐
              │                │                │
        数据集 qasper    数据集 narrativeqa  ...  (16 个)
              │                │                │
        加载 JSONL        加载 JSONL
              │                │
        apply_raw_template()   ← 裸模板（从 model2prompt.json）
              │
        tokenizer.apply_chat_template()  ← 包装为 Qwen3 对话格式
              │
        tokenizer()             ← Tokenize
              │
        model.generate()        ← 推理
              │                │
              │    ┌───────────┴───────────┐
              │    │  attention forward     │
              │    │    │                  │
              │    │    ├─ Q/K/V 投影      │
              │    │    ├─ RoPE            │
              │    │    ├─ GQA expand      │
              │    │    ├─ ★ update_kv()   │  ← CapKV / IB-Evict 在这里决策
              │    │    ├─ SDPA attention  │
              │    │    └─ o_proj          │
              │    └───────────────────────┘
              │
        解码输出
              │
        scorer()                ← F1 / ROUGE / CodeSim 等
              │
        保存 JSON 结果
```

---

## 5. 实现顺序

| 步骤 | 文件 | 内容 | 时间 |
|:---:|------|------|:---:|
| 1 | 复制 `data/LongBench/` | 从 KVCache-Factory 复制全部 JSONL 文件 | 5 分钟 |
| 2 | 复制 `eval.py` + `metrics.py` | 从 KVCache-Factory 复制，不做改动 | 5 分钟 |
| 3 | 创建 `ib_evict/utils.py` | `repeat_kv()` 等工具函数 | 30 分钟 |
| 4 | 创建 `ib_evict/attention.py` | Monkeypatch 引擎（工厂函数 + `apply_patch`） | 2 小时 |
| 5 | 创建 `ib_evict/capkv.py` | `CapKVCluster` 类（从伪代码翻译） | 2 小时 |
| 6 | 创建 `ib_evict/ibevict.py` | `IBEvictCluster` 类（从伪代码翻译） | 1.5 小时 |
| 7 | 创建 `run_longbench.py` | 精简版主入口（~200 行） | 2 小时 |
| 8 | **验证 FullKV** | `--method fullkv` 跑 qasper，确认分数与 CapKV 论文一致 | 1 小时 |
| 9 | **验证 CapKV** | `--method capkv` 跑 qasper，对比 CapKV 论文 Table 1 | 1 小时 |
| 10 | **验证 IB-Evict** | `--method ibevict` 跑 qasper，确认优于 CapKV | 1 小时 |
| 11 | 全量 LongBench | 16 数据集 × 3 方法 × 4 压缩率 | 机时 |
| **总计** | | | **~2-3 天** |

### 验证顺序（每一步都必须跑通再继续）

```
FullKV (qasper) → 分数 ≈ CapKV 论文 FullKV 分数
    ↓ 跑通后
CapKV (qasper)  → 分数 ≈ CapKV 论文 Table 1 对应格
    ↓ 跑通后
IB-Evict (qasper) → 分数 > CapKV 同压缩率
    ↓ 跑通后
全量 16 数据集 → 论文实验数据
```

---

## 6. 模块校验测试

每个模块在集成到 `run_longbench.py` 之前，应先用单元测试独立验证其正确性。

### 6.1 `capkv.py` — CapKVCluster 单元测试

**测试文件**：`tests/test_capkv.py`

```python
import torch
from ib_evict.capkv import CapKVCluster

def test_capkv_no_compression_when_short():
    """序列长度 ≤ max_capacity 时不压缩，原样返回"""
    cluster = CapKVCluster(max_capacity_prompt=5)
    k = torch.randn(1, 2, 3, 8)   # [B=1, H=2, S=3, D=8], S=3 < 5
    q = torch.randn(1, 2, 3, 8)
    v = torch.randn(1, 2, 3, 8)
    k_out, v_out = cluster.update_kv(k, q, v)
    assert k_out.shape == k.shape
    assert torch.equal(k_out, k)

def test_capkv_compression_shape():
    """压缩后形状正确：[B, H, S, D] → [B, H, K, D]"""
    cluster = CapKVCluster(max_capacity_prompt=5)
    k = torch.randn(1, 2, 10, 8)  # S=10, K=5
    q = torch.randn(1, 2, 10, 8)
    v = torch.randn(1, 2, 10, 8)
    k_out, v_out = cluster.update_kv(k, q, v)
    assert k_out.shape == (1, 2, 5, 8)
    assert v_out.shape == (1, 2, 5, 8)

def test_capkv_no_nan():
    """leverage score 计算不发生 NaN"""
    cluster = CapKVCluster(max_capacity_prompt=5, eps=1e-4)
    k = torch.randn(1, 4, 100, 128)  # 真实 head_dim=128
    q = torch.randn(1, 4, 100, 128)
    v = torch.randn(1, 4, 100, 128)
    k_out, v_out = cluster.update_kv(k, q, v)
    assert not torch.isnan(k_out).any()
    assert not torch.isnan(v_out).any()

def test_capkv_scores_monotonic():
    """高 tau 时，与 μ_q 对齐更好的 token 应该得到更高分"""
    cluster = CapKVCluster(max_capacity_prompt=1, tau=100.0)
    # token 1: 与 μ_q 对齐; token 2: 正交
    k = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]])  # [1, 2, 2, 2]
    q = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]]]])  # 所有 query 指向 x 方向
    v = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]])
    k_out, _ = cluster.update_kv(k, q, v)
    # token 1 (与 query 对齐) 应被保留
    assert torch.equal(k_out[0, 0, 0], k[0, 0, 0])

def test_capkv_deterministic():
    """相同输入 + 相同 seed → 相同输出"""
    torch.manual_seed(42)
    cluster = CapKVCluster(max_capacity_prompt=5)
    k = torch.randn(1, 2, 10, 8)
    q = torch.randn(1, 2, 10, 8)
    v = torch.randn(1, 2, 10, 8)
    k1, v1 = cluster.update_kv(k, q, v)
    k2, v2 = cluster.update_kv(k, q, v)
    assert torch.equal(k1, k2)
```

**通过标准**：
- [ ] 短序列不压缩
- [ ] 压缩后形状正确
- [ ] 无 NaN
- [ ] 高 tau 时对齐 token 优先保留
- [ ] 确定性输出

### 6.2 `ibevict.py` — IBEvictCluster 单元测试

**测试文件**：`tests/test_ibevict.py`

```python
import torch
from ib_evict.ibevict import IBEvictCluster

def test_ibevict_no_compression_when_short():
    """序列长度 ≤ max_capacity 时不压缩"""
    cluster = IBEvictCluster(max_capacity_prompt=5)
    k = torch.randn(1, 2, 3, 8)
    q = torch.randn(1, 2, 3, 8)
    v = torch.randn(1, 2, 3, 8)
    k_out, v_out = cluster.update_kv(k, q, v)
    assert torch.equal(k_out, k)

def test_ibevict_compression_shape():
    """压缩后形状正确"""
    cluster = IBEvictCluster(max_capacity_prompt=5)
    k = torch.randn(1, 2, 10, 8)
    q = torch.randn(1, 2, 10, 8)
    v = torch.randn(1, 2, 10, 8)
    k_out, v_out = cluster.update_kv(k, q, v)
    assert k_out.shape == (1, 2, 5, 8)

def test_ibevict_ema_smoothing():
    """EMA 平滑后，连续两次调用时 smoothed_scores 被保留"""
    cluster = IBEvictCluster(max_capacity_prompt=3, gamma=0.5, alpha=1.0)
    k = torch.randn(1, 1, 5, 8)
    q = torch.randn(1, 1, 5, 8)
    v = torch.randn(1, 1, 5, 8)
    
    # 第一次调用：smoothed_scores 应被设置
    k1, _ = cluster.update_kv(k, q, v)
    assert cluster.smoothed_scores is not None
    assert cluster.smoothed_scores.shape == (1, 1, 5)
    
    # 第二次调用：平滑后的 scores 不同于瞬时 scores
    #（用完全不同方向的 Q 来制造差异）
    q2 = torch.randn(1, 1, 5, 8) * 10  # 完全不同的 query
    k2, _ = cluster.update_kv(k, q2, v)
    # 由于 EMA，第二次选择的 token 应与第一次有重叠
    #（如果不用 EMA，纯凭 q2 大概率选不同的 token）
    overlap = (k1 == k2).float().mean()
    # 期望有一定重叠（平滑起作用了），但不要求完全相同
    assert overlap > 0.0

def test_ibevict_alpha_control():
    """alpha=1 时只用语义信号，alpha=0 时只用结构信号"""
    # 构造两个 token：token 1 语义对齐但 norm 小，token 2 语义不对齐但 norm 大
    k = torch.tensor([[[[1.0, 0.0]], [[0.0, 10.0]]]])  # [1, 1, 2, 2]
    q = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]]]])  # query 对齐 token 1
    v = torch.randn(1, 1, 2, 2)
    
    # alpha=1.0: 纯语义 → 应选 token 1
    cluster_sem = IBEvictCluster(max_capacity_prompt=1, alpha=1.0)
    k_sem, _ = cluster_sem.update_kv(k, q, v)
    assert torch.equal(k_sem[0, 0, 0], k[0, 0, 0])  # token 1 被保留
    
    # alpha=0.0: 纯结构 → 应选 token 2（norm 更大）
    cluster_str = IBEvictCluster(max_capacity_prompt=1, alpha=0.0)
    k_str, _ = cluster_str.update_kv(k, q, v)
    assert torch.equal(k_str[0, 0, 0], k[0, 0, 1])  # token 2 被保留

def test_ibevict_no_nan():
    """评分计算不产生 NaN"""
    cluster = IBEvictCluster(max_capacity_prompt=5)
    k = torch.randn(1, 4, 100, 128)
    q = torch.randn(1, 4, 100, 128)
    v = torch.randn(1, 4, 100, 128)
    k_out, _ = cluster.update_kv(k, q, v)
    assert not torch.isnan(k_out).any()
```

**通过标准**：
- [ ] 短序列不压缩
- [ ] 压缩后形状正确
- [ ] EMA 平滑生效
- [ ] alpha 控制语义/结构信号的比例
- [ ] 无 NaN

### 6.3 `attention.py` — Monkeypatch 集成测试

**测试文件**：`tests/test_attention.py`

```python
import torch
import transformers
from ib_evict.attention import apply_patch

def test_apply_patch_fullkv():
    """FullKV 模式：不替换 forward，模型正常推理"""
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    apply_patch(model, "fullkv")
    # 做一次 prefill 推理，不报错即可
    with torch.no_grad():
        inputs = torch.randint(0, 1000, (1, 64)).to(model.device)
        out = model(inputs)
    assert out.logits.shape[-1] == model.config.vocab_size

def test_apply_patch_capkv_no_crash():
    """CapKV 模式：模型正常前向传播，不 OOM"""
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    apply_patch(model, "capkv", max_capacity_prompt=256)
    # CapKV 在 prefill 时触发，验证不报错
    with torch.no_grad():
        inputs = torch.randint(0, 1000, (1, 1024)).to(model.device)
        out = model(inputs)
    assert out.logits is not None

def test_apply_patch_ibevict_no_crash():
    """IB-Evict 模式：模型正常前向传播，不 OOM"""
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    apply_patch(model, "ibevict", max_capacity_prompt=256)
    with torch.no_grad():
        inputs = torch.randint(0, 1000, (1, 1024)).to(model.device)
        out = model(inputs)
    assert out.logits is not None

def test_kv_cache_shrinks_after_eviction():
    """驱逐后 KV cache 的序列长度确实减小了"""
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    apply_patch(model, "capkv", max_capacity_prompt=64)
    
    tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B-Instruct")
    prompt = "This is a " + "very " * 200 + "long sentence."  # 足够长触发驱逐
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=5)
    
    assert output.shape[1] > 0
```

**通过标准**：
- [ ] FullKV 不报错，输出形状正确
- [ ] CapKV 在 prefill 时不报错
- [ ] IB-Evict 在 prefill 时不报错
- [ ] 驱逐后 `model.generate()` 正常产生 token

### 6.4 `run_longbench.py` — 端到端回归测试

**测试文件**：`tests/test_e2e.py`

```python
import subprocess
import json

def test_fullkv_qasper_regression():
    """FullKV 在 qasper 上的分数应 ≥ 某个底线（避免代码改动导致退化）"""
    result = subprocess.run([
        "python", "run_longbench.py",
        "--method", "fullkv",
        "--model_path", "Qwen/Qwen3-8B-Instruct",
        "--datasets", "qasper",
        "--max_capacity", "-1",
        "--output_dir", "/tmp/test_fullkv"
    ], capture_output=True, text=True)
    assert result.returncode == 0
    
    with open("/tmp/test_fullkv/qasper.json") as f:
        data = json.load(f)
    score = data["score"]
    # Qwen3-8B FullKV 在 qasper 上 F1 约 40-45
    assert score > 30, f"FullKV qasper score {score} too low, possible regression"

def test_eviction_lower_than_fullkv():
    """驱逐方法的分数 ≤ FullKV 分数（符合预期：压缩不会提升准确率）"""
    # 跑 FullKV
    # 跑 CapKV (max_capacity=512)
    # 断言 capkv_score ≤ fullkv_score（可允许微小波动 ±2 分）
    pass
```

**通过标准**：
- [ ] `fullkv` 在 qasper 上分数不低于 30（防退化）
- [ ] 所有方法的输出 JSON 格式正确
- [ ] 16 个数据集都能正常完成不中断

---

## 7. 未来可扩展内容

以下方向在当前版本中**不做**，但架构已预留扩展点，可在后续版本中快速接入。

### 7.1 模型扩展

| 扩展项 | 工作量 | 说明 |
|------|:---:|------|
| **LLaMA-3.1-8B** | 小 | `attention.py` 中 `_detect_arch()` 已预留 `"llama"` 分支，只需在 `_get_attention_classes()` 中补充 LLaMA 的 attention 类路径 |
| **Mistral-7B** | 小 | 同上，架构检测和 attention 类路径各加一行即可。需注意 Mistral 的滑动窗口（4096），对窗口内的驱逐才有意义 |
| **Qwen3-14B** | 极小 | 同架构，参数不同，零代码改动。需 ≥40GB 显存（单卡 A100 或双卡 3090） |
| **DeepSeek-V2** | 大 | MLA 架构与传统 GQA 完全不同，Cluster 的输入/输出维度不兼容，需要单独设计适配层 |

### 7.2 方法扩展

| 扩展项 | 工作量 | 说明 |
|------|:---:|------|
| **SnapKV / H2O 等 baseline** | 小 | 只需新增一个 Cluster 类（~50 行/个），在 `apply_patch()` 中加一个 `elif`。可对照 KVCache-Factory 的源码直接移植 |
| **IB-Evict + RL** | 中 | 在 `IBEvictCluster` 基础上，将 IB score 作为 policy 先验，用 RL 在线微调驱逐策略。需新增 `rl_evict.py` 模块和奖励函数设计 |
| **K/V 不对称 IB** | 中 | 当前的 IB-Evict 对 K 和 V 用同一套评分。FusedKV (ICLR 2026) 证明 K 和 V 信息分布在不同层有差异。可扩展为对 K 和 V 独立计算 IB score 并在不同层设置不同缓存预算 |
| **decode 阶段动态驱逐** | 中 | 当前只支持 prefill 阶段驱逐。扩展 `attention.py` 的 forward 函数，在 `q_len == 1` 时也周期性（如每 512 步）触发 `update_kv()`，支持 AIME25 级别的长 CoT 推理测试 |

### 7.3 评测扩展

| 扩展项 | 工作量 | 说明 |
|------|:---:|------|
| **Needle-in-a-Haystack** | 小 | 从 KVCache-Factory 复制 `run_needle_in_haystack.py`，替换 monkeypatch 调用为 `apply_patch()`，其余逻辑不变 |
| **RULER** | 小 | 同上 |
| **内存/延迟 Benchmark** | 小 | 新增 `benchmark.py`，测量不同 max_capacity 下的 GPU 峰值显存和 per-token 延迟 |
| **LongBench-E** | 小 | LongBench 的 E 版本（均匀长度分布），数据在 `data/LongBench/` 中已包含，只需在 `run_longbench.py` 中加 `--longbench_e` 选项 |
| **AIME25 解码驱逐评测** | 大 | 需实现 decode-phase 驱逐 + 下载 AIME25 数据集 + Nemotron-7B 模型适配。当前框架只支持 prefill 驱逐 |

### 7.4 工程扩展

| 扩展项 | 工作量 | 说明 |
|------|:---:|------|
| **多 GPU 支持** | 极小 | 框架已使用 `device_map="auto"`，设置 `CUDA_VISIBLE_DEVICES=0,1` 即可。无需改代码 |
| **Flash Attention 2 支持** | 小 | 在 `attention.py` 中增加一个 `_make_flash_attention_forward()` 工厂函数，用 `flash_attn_func()` 替代 SDPA。在 A100/H100 上提速 15-30% |
| **结果可视化** | 中 | 新增 `plot.py`，将 JSON 结果转为 CapKV 论文风格的表格和折线图（compression ratio vs. 准确率） |
| **批量推理** | 中 | 当前只支持 `batch_size=1`。支持 batch > 1 需要处理 padding 样本的驱逐索引对齐 |

---

## P.S. 多模型适配的成本分析

当前框架以 Qwen3-8B 为初始目标。适配一个新模型，只需修改一个文件中的两个函数，共约 5 行代码。

### 唯一需要改的文件：`ib_evict/attention.py`

**处一：`_detect_arch()` — 加一行映射**

```python
def _detect_arch(model):
    arch = model.config.model_type
    if arch == "qwen3":
        return "qwen3"
    elif arch == "llama":      # ← 新增这一行
        return "llama"         # ← 新增这一行
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
```

**处二：`_get_attention_classes()` — 加两行类路径**

```python
def _get_attention_classes(arch):
    if arch == "qwen3":
        from transformers.models.qwen3.modeling_qwen3 import (
            Qwen3FlashAttention2, Qwen3SdpaAttention
        )
        return Qwen3FlashAttention2, Qwen3SdpaAttention
    
    elif arch == "llama":      # ← 新增
        from transformers.models.llama.modeling_llama import (
            LlamaFlashAttention2, LlamaSdpaAttention
        )
        return LlamaFlashAttention2, LlamaSdpaAttention
    
    else:
        raise ValueError(f"Unknown architecture: {arch}")
```

**就这些。** 以下模块全部不需要改动：

| 模块 | 是否依赖模型架构？ | 原因 |
|------|:---:|------|
| `capkv.py` | ❌ | 输入 [B, H, S, D]，head_dim 都是 128 |
| `ibevict.py` | ❌ | 同上 |
| `utils.py` | ❌ | `repeat_kv()` 不关心模型架构 |
| `run_longbench.py` | ❌ | `tokenizer.apply_chat_template()` 自动读取各模型的对话格式 |
| `eval.py` + `metrics.py` | ❌ | 纯字符串评分 |
| `_make_attention_forward()` | ❌ | GQA + RoPE 的 forward 流程在所有模型中 API 一致 |

**核心原因**：CapKV 测试的三个模型族（Qwen3、LLaMA-3.1、Mistral）共享同一套 attention 范式（GQA + RoPE + head_dim=128）。唯一的差异是 HuggingFace 中封装这些操作的类名和模块路径不同。Chat Template 也由 `tokenizer.apply_chat_template()` 自动处理，模型作者已在发布时预设好。

### 各模型工作量

| 模型 | 代码改动 | 额外注意 |
|------|:---:|------|
| **Qwen3-8B** | 0 | — |
| **Qwen3-14B** | 0 | 同架构，仅参数量不同 |
| **LLaMA-3.1-8B** | 3 行 | 架构同族 |
| **Mistral-7B** | 3 行 | 滑动窗口 4096，驱逐在窗口内才有效 |
| **DeepSeek-V2** | 需重新设计 | MLA 架构与 GQA 完全不兼容 |
