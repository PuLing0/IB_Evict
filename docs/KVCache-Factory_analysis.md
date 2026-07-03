# KVCache-Factory 项目分析

> **本地路径**：`/Users/sijuzheng/research/2026-Q1/project/IB_Evict/KVCache-Factory/`
>
> **GitHub**：https://github.com/Zefan-Cai/KVCache-Factory
>
> **分析日期**：2026-07-02

---

## 一、一句话总结

KVCache-Factory 是一个**统一 KV Cache 压缩方法的评测框架**，将 SnapKV、H2O、StreamingLLM、PyramidKV 等多种 KV Cache 驱逐/压缩算法集成在同一个代码库中，提供一致的 LongBench / Needle-in-a-Haystack / RULER 评测接口。源自 PyramidKV 项目，后扩展为通用框架。

---

## 二、项目做了什么事

### 2.1 核心功能

提供一个"即插即用"的实验平台，让你可以在**不关心模型内部实现细节**的情况下，快速对比不同 KV Cache 驱逐方法的性能：

```
你只需要指定 --method snapkv，框架自动：
  1. 加载 HuggingFace 模型
  2. Monkeypatch 其 attention forward 函数为带驱逐逻辑的版本
  3. 运行 LongBench / Needle / RULER 评测
  4. 输出 JSON 结果 + 评分
```

### 2.2 支持的方法（16 种）

| 类别 | 方法 | `--method` 值 | 机制 |
|------|------|:---:|------|
| **Baseline** | FullKV | `fullkv` | 不压缩，保留全部 KV Cache |
| **Eviction** | StreamingLLM | `streamingllm` | attention-sink + 滑动窗口 |
| | H2O | `h2o` | 累积 attention 分数，保留 heavy-hitter token |
| | SnapKV | `snapkv` | 观察窗口 attention voting + pooling |
| | PyramidKV | `pyramidkv` | 层间金字塔形缓存预算分配 |
| | AdaKV | `adakv` | 按 head 自适应缓存预算 |
| | HeadKV | `headkv` | head-aware retrieval/reasoning 缓存分配 |
| | L2Norm | `l2norm` | 用 key/value 的 L2 范数作为重要性 |
| **Query-aware** | Quest | `quest` | 基于 page-level key min/max 元数据的查询感知选择 |
| **Key pruning** | ThinK | `think` | query-driven key-channel 剪枝 |
| **Encoding eviction** | NACL | `nacl` | proxy-token 分数减少 + 随机驱逐 |
| | Scissorhands | `scissorhands` | 历史重要性累积 + 固定预算 pivot token |
| **Cross-layer** | MiniCache | `minicache` | 相邻层 SLERP 方向共享 + 幅度恢复 |
| **Merge** | CAM | `cam` | attention-informed value 聚合 |
| **Sparse prefill** | MInference | `minference` | 稀疏预填充加速（可选依赖） |
| **Quantization** | KIVI/KVQuant/GEAR | `--quant_method` | KV Cache 量化（独立于驱逐方法） |

### 2.3 支持的评测基准

| Benchmark | 入口文件 | 特点 |
|-----------|---------|------|
| **LongBench** | `run_longbench.py` | 16 个长上下文任务（6 大类），主评测集 |
| **Needle-in-a-Haystack** | `run_needle_in_haystack.py` | 长上下文检索压力测试 |
| **RULER** | `run_ruler.py` | 更严格的长上下文评测（13 子任务） |
| **Latency/Memory** | `scripts/benchmark_latency_memory.py` | 延迟和内存 Benchmark |

### 2.4 支持的模型架构

| 模型族 | Attention 路径 |
|--------|:---:|
| LLaMA (2/3/3.1) | Flash Attention 2 / SDPA / Eager |
| Mistral | Flash Attention 2 / SDPA / Eager |
| Qwen3 | 通过 LLaMA monkeypatch 兼容 |

---

## 三、架构详解

### 3.1 目录结构

```
KVCache-Factory/
├── run_longbench.py            ← LongBench 评测入口
├── run_needle_in_haystack.py   ← Needle 评测入口
├── run_ruler.py                ← RULER 评测入口
├── eval.py                     ← 评分计算（F1/ROUGE/CodeSim 等）
├── metrics.py                  ← 各数据集的评分函数实现
│
├── pyramidkv/                  ← 核心算法库
│   ├── monkeypatch.py          ← 方法注册中心（核心！）
│   ├── llama_model.py          ← LLaMA 的 forward monkeypatch（2905 行）
│   ├── mistral_model.py        ← Mistral 的 forward monkeypatch
│   ├── pyramidkv_utils.py      ← 核心工具类（PyramidKVCluster、SnapKVCluster 等，1427 行）
│   ├── quest.py                ← Quest 方法实现
│   ├── nacl.py                 ← NACL 方法实现
│   ├── scissorhands.py         ← Scissorhands 方法实现
│   ├── minicache.py            ← MiniCache 方法实现
│   ├── minference.py           ← MInference 方法实现
│   ├── quantcache.py           ← 量化 KV Cache 后端
│   ├── quantization.py         ← 量化配置（KIVI/KVQuant/GEAR）
│   ├── eval_utils.py           ← 评测工具函数
│   ├── generation_state.py     ← 生成状态管理
│   └── viztools/               ← 注意力可视化工具
│
├── data/                       ← LongBench 数据
├── scripts/                    ← 评测脚本 + 可视化
├── tests/                      ← 单元测试
└── docs/                       ← 文档
```

### 3.2 核心工作机制：Monkeypatch

KVCache-Factory 的核心设计模式是 **Monkeypatch**（猴子补丁）——在运行时替换 HuggingFace 模型的 attention forward 方法。

#### 调用链

```
run_longbench.py
  │
  ├── replace_llama(args.method)      # monkeypatch.py:19
  │   │
  │   └── transformers.models.llama.modeling_llama.LlamaFlashAttention2.forward
  │       = llama_flash_attn2_forward_SnapKV   # 替换为自定义函数
  │
  ├── model = AutoModelForCausalLM.from_pretrained(...)   # 正常加载
  │
  └── model.generate(...)             # 内部调用已被替换的 forward
      │
      └── llama_flash_attn2_forward_SnapKV(...)
          ├── 投影 hidden_states → Q, K, V
          ├── 应用 RoPE
          ├── if q_len > 1 (prefill):
          │     init_snapkv(self)                    # 初始化 SnapKVCluster
          │     key_states, value_states = self.kv_cluster.update_kv(
          │         key_states, query_states, value_states, ...
          │     )                                    # ★ 这里做驱逐
          ├── 更新 KV cache
          └── 调用 flash_attn_func(Q, K_compressed, V_compressed)  # ★ 用裁剪后的 KV
```

#### 关键接口：`XxxCluster.update_kv()`

所有驱逐方法的核心都是一个 `XxxCluster` 类，它必须实现一个 `update_kv` 方法：

```python
def update_kv(self, key_states, query_states, value_states,
              attention_mask, num_key_value_groups):
    """
    Args:
        key_states:   [B, H_kv, S, D]
        query_states: [B, H_q,  S, D]
        value_states: [B, H_kv, S, D]
    
    Returns:
        (compressed_key_states, compressed_value_states)
    """
```

这个方法在 prefill 阶段被调用（`q_len > 1`），对 KV cache 进行压缩。压缩后的 KV 用于后续的 attention 计算和 decode 阶段。

### 3.3 monkeypatch.py 中的方法注册

`monkeypatch.py` 是**唯一的注册点**。添加新方法只需要在这个文件中：

1. 导入新的 forward 函数
2. 在 `replace_llama()` 中添加 `elif method == "new_method":` 分支
3. 将对应的 `LlamaAttention.forward` / `LlamaFlashAttention2.forward` / `LlamaSdpaAttention.forward` 替换

```python
# monkeypatch.py（简化示意）

def replace_llama(method):
    if method == "snapkv":
        # 导入 SnapKV 专用 forward
        from pyramidkv.llama_model import llama_flash_attn2_forward_SnapKV
        # 替换 Flash Attention 2 路径
        transformers.models.llama.modeling_llama.LlamaFlashAttention2.forward = \
            llama_flash_attn2_forward_SnapKV
        # 同样替换 SDPA 和 Eager 路径...
    
    elif method == "capkv":    # ← 我们的新方法
        from pyramidkv.llama_model import llama_flash_attn2_forward_CapKV
        ...
```

### 3.4 llama_model.py 中的 forward 函数模板

每个驱逐方法对应 `llama_model.py` 中 3 个 forward 函数（Flash Attention 2 / SDPA / Eager 各一个）。以 SnapKV 为例，核心逻辑是：

```python
def llama_flash_attn2_forward_SnapKV(self, hidden_states, ...):
    # 1. 投影：hidden_states → Q, K, V
    query_states = self.q_proj(hidden_states) ...
    key_states = self.k_proj(hidden_states) ...
    value_states = self.v_proj(hidden_states) ...
    
    # 2. 重塑 + RoPE
    query_states = query_states.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
    cos, sin = self.rotary_emb(value_states, position_ids)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    
    # 3. ★ 初始化 cluster + 驱逐（仅 prefill 阶段）
    init_snapkv(self)                                 # 初始化 SnapKVCluster
    key_states, value_states = maybe_repeat_kv_before_cache(...)  # GQA 处理
    
    if q_len > 1:                                     # Prefill 阶段
        key_states, value_states = self.kv_cluster.update_kv(
            key_states, query_states, value_states, attention_mask,
            num_key_value_groups
        )                                             # ★ 这里做驱逐！
        kv_seq_len = key_states.shape[-2]             # 更新序列长度
    
    # 4. 更新 KV cache 并做 Flash Attention
    ...
    attn_output = _flash_attention_forward(
        self, query_states, key_states, value_states, ...
    )
    
    # 5. 输出投影
    attn_output = self.o_proj(attn_output)
    return attn_output, None, past_key_value
```

### 3.5 pyramidkv_utils.py 中的 Cluster 类

`pyramidkv_utils.py`（1427 行）是整个框架的"算法引擎"，包含：

| 类/函数 | 用途 | 行数 |
|---------|------|:---:|
| `PyramidKVCluster` | 金字塔形层间缓存分配 | ~148 行 |
| `SnapKVCluster` | 观察窗口 attention voting + pooling | ~50 行 |
| `H2OCluster` | 累积 attention 分数 | ~ |
| `StreamingLLMCluster` | attention-sink + 滑动窗口 | ~ |
| `CAMCluster` | attention-informed value 合并 | ~ |
| `L2NormCluster` | L2 范数评分 | ~ |
| `key_pruner_query_driven()` | ThinK 的 query-driven key-channel 剪枝 | ~ |
| `merge_kv()` | KV 合并工具函数 | ~ |
| `_gqa_groups()` | GQA 分组检测 | ~ |
| `_select_topk_kv()` | Top-K 选择 + 裁剪 | ~ |
| `DynamicCacheSplitHeadFlatten` | AdaKV 专用缓存类 | ~ |

这些 Cluster 类的共同接口是 `update_kv()`。

---

## 四、对 IB-Evict 实现的关键启示

### 4.1 我们已经学到的

| 知识点 | 来源 | 对实现的帮助 |
|--------|------|-------------|
| Monkeypatch 模式 | `monkeypatch.py` + `llama_model.py` | 清楚了如何注册新方法和替换 forward |
| `update_kv()` 接口 | `pyramidkv_utils.py` | 清楚了 Cluster 类需要实现的接口 |
| GQA 处理 | `_gqa_groups()`, `repeat_kv()` | 清楚了如何正确处理 GQA 模型的 head 分组 |
| FlashAttention 2 / SDPA / Eager 三种路径 | `llama_model.py` 中的三个 forward 函数 | 清楚了需要为三种 attention 实现分别创建 forward |
| `init_xxx()` 初始化模式 | `pyramidkv_utils.py` | 清楚了如何为 attention module 动态附加 Cluster |
| `run_longbench.py` 的参数注入 | `run_longbench.py` 第 205-250 行 | 清楚了如何添加新方法的 CLI 参数 |
| `--kv_cache_granularity` 支持 | `monkeypatch.py` + utils | 清楚了 query_head vs kv_head 两种缓存粒度 |

### 4.2 修正后的实现清单

基于对源码的深入阅读，之前写的 `impl_plan.md` 中的一个细节需要修正：

**修正**：不需要新建 `pyramidkv/monkeypatch/__init__.py`（KVCache-Factory 中没有这个目录）。方法注册直接通过 `pyramidkv/monkeypatch.py` 和 `pyramidkv/llama_model.py` 完成。

**实际需要修改/新建的文件**：

| 文件 | 操作 | 内容 |
|------|:---:|------|
| `pyramidkv/pyramidkv_utils.py` | **修改** | 新增 `CapKVCluster` 和 `IBEvictCluster` 类 |
| `pyramidkv/llama_model.py` | **修改** | 新增 3 个 forward 函数（Flash/SDPA/Eager） |
| `pyramidkv/monkeypatch.py` | **修改** | 在 `replace_llama()` 中新增 `capkv`/`ibevict` 分支 |
| `run_longbench.py` | **修改** | 新增 `capkv`/`ibevict` 的方法判断和参数 |

---

## 五、项目关键注意事项

从 README 和源码中提炼的关键约束：

1. **transformers 版本锁定在 4.44.2**：monkeypatch 对版本敏感，不能用更高版本
2. **Flash Attention 2 需要单独安装**：`pip install flash-attn --no-build-isolation`
3. **batch size 必须为 1**：当前不支持 batch inference（`--eval_batch_size 1`）
4. **ThinK 只能用 eager attention**：`--method think` 需要 `--attn_implementation eager`
5. **Llama-3 需要 chat template**：非 few-shot 数据集自动应用 `<|begin_of_text|>...<|eot_id|>` 包装
6. **Needle-in-a-Haystack 支持的方法有限**：只支持 `pyramidkv`, `snapkv`, `streamingllm`, `h2o`, `cam`
7. **SDPA 模式兼容**：如果 GPU 不支持 Flash Attention 2（如 V100/3090），可以用 `--attn_implementation sdpa`
8. **调试模式**：设置 `KVCACHE_FACTORY_DEBUG=1` 环境变量可打印 per-layer 容量诊断信息

---

## 六、与 IB-Evict 实现的关系

KVCache-Factory 是我们实现 CapKV baseline 和 IB-Evict 的**理想基础平台**，原因：

1. **已集成评测**：LongBench / Needle / RULER 三条评测线已就绪
2. **已处理模型兼容**：LLaMA / Qwen3 / Mistral 的 attention monkeypatch 已成熟
3. **已处理 GQA**：`_gqa_groups()` 和 `repeat_kv()` 已正确实现 query-head 到 kv-head 的映射
4. **已有 16 种方法的代码范式**：直接参照 SnapKVCluster 或 PyramidKVCluster 的模式即可快速实现
5. **社区活跃**：GitHub 上有 123 commits，多 GPU 推理、量化缓存等高级功能也已支持

---

## 七、GPU 显存需求分析（Qwen3-8B-Instruct + LongBench）

### 7.1 模型参数

| 组件 | 值 |
|------|-----|
| 参数量 | 8.2B |
| FP16 权重 | ~16.4 GB |
| 层数 | 40 |
| Query heads | 64 |
| KV heads | 8（GQA，每 8 个 query head 共享 1 个 KV head） |
| head_dim | 128 |
| hidden_dim | 4096 |

### 7.2 KV Cache 计算（per token × 40 层）

| 每 token 开销 | 计算 | 大小 |
|:---:|------|:---:|
| Key | 8 heads × 128 dim × 2 bytes (FP16) | 2,048 bytes |
| Value | 8 heads × 128 dim × 2 bytes (FP16) | 2,048 bytes |
| **每 token 每层** | | **4 KB** |
| **每 token 全 40 层** | 40 × 4 KB | **160 KB** |

### 7.3 各场景显存估算

| 场景 | 上下文长度 | KV Cache | 权重 + 激活 + 框架 | **总显存** | 适合 GPU |
|------|:---:|:---:|:---:|:---:|:---:|
| **FullKV（典型 LongBench）** | 10K tokens | ~1.6 GB | ~19 GB | **~21 GB** | ✅ RTX 3090/4090 (24GB) |
| **FullKV（最坏情况）** | 15K tokens | ~2.4 GB | ~19 GB | **~22 GB** | ✅ RTX 3090/4090 |
| **CapKV / SnapKV（max_capacity=512）** | 任意长度 | ~80 MB | ~19 GB | **~19 GB** | ✅ 任何 24GB GPU |
| **CapKV / SnapKV（max_capacity=2048）** | 任意长度 | ~330 MB | ~19 GB | **~19.5 GB** | ✅ 任何 24GB GPU |
| **FullKV 32K 上下文** | 32K | ~5.1 GB | ~19 GB | **~24.5 GB** | ⚠️ 24GB 可能 OOM |

### 7.4 GPU 兼容性总结

| GPU | FullKV (10K) | CapKV/SnapKV (any length) | FullKV (32K) |
|-----|:---:|:---:|:---:|
| **RTX 3090 / 4090 (24 GB)** | ✅ 可以 | ✅ 可以 | ⚠️ 危险，可能 OOM |
| **2× RTX 3090/4090 (48 GB)** | ✅ | ✅ | ✅ |
| **A100 (40 GB)** | ✅ | ✅ | ✅ |
| **A100 (80 GB)** | ✅ | ✅ | ✅ |
| **V100 (32 GB)** | ✅ | ✅ | ✅ |

**关键点**：LongBench 上下文一般在 5K-15K，**单张 24GB 消费级 GPU 就可以跑 FullKV baseline 和所有驱逐方法的全量实验**。CapKV 的 max_capacity_prompts 设为 2048 已是论文中最大保留量（对应 0.9 压缩率），此时 KV cache 仅 ~330 MB，对显存的边际影响可忽略。不需要 A100，不需要多卡。

### 7.5 推荐策略：先单卡，不行再切多卡

**建议优先用单卡测试**：

1. 先用单卡跑一个轻量数据集（如 `--datasets qasper`），确认 FullKV 和 CapKV 都能稳定运行
2. 再跑全量 16 数据集。LongBench 绝大多数样本上下文 ≤15K，单张 24GB 大概率能过
3. 如果个别长样本（如 GovReport 接近 15K）导致 OOM，KVCache-Factory 的 `run_longbench.py` 会自动用 `model_max_len=7500` 截断 Llama-3 模型的 prompt（见代码中 `model2maxlen`），对 Qwen3 不一定触发但可以参考

**如果单卡真的 OOM，再切多卡**。KVCache-Factory 已原生支持多 GPU 推理，`run_longbench.py` 加载模型时使用 `device_map="auto"`，会自动跨 GPU 分布模型层和 KV cache。**不需要改代码**：

```bash
# 指定使用多张 GPU
export CUDA_VISIBLE_DEVICES=0,1

python run_longbench.py \
    --method FullKV \
    --model_path /path/to/Qwen3-8B-Instruct \
    --datasets narrativeqa
```

HuggingFace 的 `device_map="auto"` 会自动把不同层分布到各 GPU 上（例如 layer 0-19 放 GPU 0，layer 20-39 放 GPU 1），KV cache 跟随对应层存储。

| 配置 | 总可用 VRAM | FullKV 32K 需求 | 结论 |
|------|:---:|:---:|:---:|
| 1× 24GB | 24 GB | ~24.5 GB | ⚠️ 大概率 OOM |
| **2× 24GB** | **48 GB** | ~24.5 GB | ✅ 完全安全，大量余量 |
| 2× 16GB (如 RTX 4060 Ti) | 32 GB | ~24.5 GB | ✅ 也可以 |

**速度影响**：双卡间有 PCIe 通信开销（非 NVLink 约每层几微秒延迟）。LongBench 单条推理场景下，速度下降通常 <10-15%，完全可接受。

**兼容性**：Monkeypatch 机制修改的是全局 `LlamaFlashAttention2.forward`，对分布在多卡上的所有层统一生效，无额外兼容性问题。
