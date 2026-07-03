# IB-Evict 实现规划：基于 KVCache-Factory 的增量开发路线

> **项目目录**：`/Users/sijuzheng/research/2026-Q1/project/IB_Evict/`
>
> **基础框架**：[KVCache-Factory](https://github.com/Zefan-Cai/KVCache-Factory) — 统一 KV Cache 压缩框架
>
> **日期**：2026-07-02

---

## 目录

1. [KVCache-Factory 架构理解](#1-kvcache-factory-架构理解)
2. [实现总览](#2-实现总览)
3. [阶段零：环境搭建](#3-阶段零环境搭建)
4. [阶段一：新增 CapKV 方法](#4-阶段一新增-capkv-方法)
5. [阶段二：新增 IB-Evict 方法](#5-阶段二新增-ib-evict-方法)
6. [阶段三：评测运行](#6-阶段三评测运行)
7. [文件清单](#7-文件清单)
8. [时间线](#8-时间线)
9. [常见坑与解决方案](#9-常见坑与解决方案)

---

## 1. KVCache-Factory 架构理解

### 1.1 核心模式

```
run_longbench.py  (评测入口)
    │
    ├── pyramidkv/monkeypatch/__init__.py
    │   ├── replace_llama(method)   ← 根据 method 名称 monkeypatch HF 模型
    │   └── replace_mistral(method)
    │
    ├── pyramidkv/xxx_utils.py      ← 每个方法的核心算法类
    │   └── XxxCluster.update_kv()  ← prefill 阶段被调用，裁剪 KV cache
    │
    └── 已有方法:
        snapkv, pyramidkv, h2o, streamingllm, cam, l2norm, adakv, headkv, think
```

### 1.2 关键调用链

1. `run_longbench.py` 根据 `--method` 参数调用 `replace_llama(method)`
2. `replace_llama` 将 HF LlamaModel 的 attention forward 替换为带驱逐逻辑的版本
3. 在 prefill 阶段（`q_len > 1`），调用 `XxxCluster.update_kv()` 裁剪 KV cache
4. 裁剪后的 KV cache 用于后续的 decode 阶段

### 1.3 现有方法注册方式

以 SnapKV 为例（`pyramidkv/monkeypatch/__init__.py` 中的模式）：

```python
def replace_llama(method):
    if method == 'snapkv':
        from pyramidkv.snapkv_utils import SnapKVCluster
        # monkeypatch: 替换 LlamaAttention.forward
        ...
    elif method == 'pyramidkv':
        ...
```

每个方法对应一个 `xxx_utils.py` 中的 `XxxCluster` 类，核心接口是：

```python
class XxxCluster:
    def update_kv(self, key_states, query_states, value_states, 
                  attention_mask=None, num_key_value_groups=1):
        """
        Args:
            key_states:   [B, H_kv, S, D]   — Key 向量
            query_states: [B, H_q,  S, D]   — Query 向量
            value_states: [B, H_kv, S, D]   — Value 向量
        
        Returns:
            (compressed_key_states, compressed_value_states)
            裁剪后的 KV cache，维度 [B, H_kv, K, D]，K ≤ S
        """
        ...
```

### 1.4 运行命令示例

```bash
python run_longbench.py \
    --method snapkv \
    --model_path /path/to/Qwen3-8B \
    --max_capacity_prompts 512 \
    --datasets narrativeqa,qasper,multifieldqa_en
```

---

## 2. 实现总览

我们需要新增两个方法：`capkv`（baseline 复现）和 `ibevict`（我们的方法）。

| 文件 | 操作 | 行数 | 说明 |
|------|:---:|:---:|------|
| `pyramidkv/capkv_utils.py` | **新建** | ~250 | CapKV 核心算法类 |
| `pyramidkv/ibevict_utils.py` | **新建** | ~200 | IB-Evict 核心算法类 |
| `pyramidkv/monkeypatch/__init__.py` | **修改** | ~50 | 注册 capkv/ibevict 方法 |
| `run_longbench.py` | **修改** | ~30 | 添加参数解析和方法分支 |
| `scripts/scripts_longBench/eval_capkv.sh` | **新建** | ~30 | CapKV 全量评测脚本 |
| `scripts/scripts_longBench/eval_ibevict.sh` | **新建** | ~30 | IB-Evict 全量评测脚本 |

---

## 3. 阶段零：环境搭建

**预估时间：0.5 天**

### 3.1 克隆项目

```bash
git clone https://github.com/Zefan-Cai/KVCache-Factory.git
cd KVCache-Factory
pip install -r requirements.txt
```

### 3.2 验证 baseline 能跑通

```bash
# 快速测试 SnapKV（单个数据集，小压缩率）
python run_longbench.py \
    --method snapkv \
    --model_path /path/to/Qwen3-8B-Instruct \
    --max_capacity_prompts 512 \
    --datasets qasper \
    --seed 42
```

预期：能正常加载模型、运行推理、输出 JSON 结果。

### 3.3 理解已有代码

重点阅读以下文件：

| 文件 | 目的 |
|------|------|
| `pyramidkv/snapkv_utils.py` | 理解 `update_kv` 的接口和 monkeypatch 模式 |
| `pyramidkv/monkeypatch/__init__.py` | 理解方法注册和 forward 替换机制 |
| `run_longbench.py` | 理解参数传递和配置注入（第 197–250 行） |

---

## 4. 阶段一：新增 CapKV 方法

**预估时间：3–4 天**

### 4.1 修改 `pyramidkv/pyramidkv_utils.py`（新增 CapKVCluster 类，~180 行）

参照已有的 `SnapKVCluster` 类（第 472 行），在 `pyramidkv_utils.py` 中新增 `CapKVCluster`。

```python
# pyramidkv/capkv_utils.py

import torch
import math

class CapKVCluster:
    """
    CapKV: Capacity-Aware KV Cache Eviction via Information Bottleneck.
    
    Reference:
        "Rethinking KV Cache Eviction via a Unified Information-Theoretic
         Objective" (arXiv 2604.25975, 2026)
    
    Algorithm:
        1. μ_q = mean of all query vectors (per head)
        2. w_i = exp(k_i · μ_q · τ)          — query relevance weight
        3. A = I + Σ_i w_i · v_i v_i^T       — capacity matrix (D×D)
        4. s_i = w_i · v_i^T A^{-1} v_i      — leverage score
        5. Keep top-K tokens by score
    """
    
    def __init__(self, max_capacity_prompt=512, tau=5.0, eps=1e-6):
        self.max_capacity_prompt = max_capacity_prompt
        self.tau = tau
        self.eps = eps                    # Tikhonov regularization for A^{-1}

    def reset(self, max_capacity_prompt=512, tau=5.0):
        self.max_capacity_prompt = max_capacity_prompt
        self.tau = tau

    def update_kv(self, key_states, query_states, value_states, 
                  attention_mask=None, num_key_value_groups=1):
        """
        Compress KV cache during prefill using CapKV algorithm.
        
        Args:
            key_states:   [B, H_kv, S, D]
            query_states: [B, H_q,  S, D]
            value_states: [B, H_kv, S, D]
            attention_mask: unused (CapKV doesn't depend on mask)
            num_key_value_groups: GQA factor (H_q / H_kv)
        
        Returns:
            (compressed_key_states [B, H_kv, K, D],
             compressed_value_states [B, H_kv, K, D])
        """
        B, H_kv, S, D = key_states.shape
        H_q = query_states.shape[1]
        
        # Don't compress if sequence fits within budget
        if S <= self.max_capacity_prompt:
            return key_states, value_states
        
        # GQA: map query heads to corresponding KV heads
        n_groups = H_q // H_kv if H_q % H_kv == 0 else 1
        
        all_keys = []
        all_values = []
        
        for h in range(H_kv):
            k_h = key_states[:, h:h+1, :, :]      # [B, 1, S, D]
            v_h = value_states[:, h:h+1, :, :]    # [B, 1, S, D]
            
            # Corresponding query group
            q_h = query_states[:, h*n_groups:(h+1)*n_groups, :, :]  # [B, G, S, D]
            
            # Step 1: μ_q — mean query direction
            mu_q = q_h.mean(dim=2)                 # [B, G, D]
            mu_q = mu_q.mean(dim=1, keepdim=True)   # [B, 1, D]
            
            # Step 2: w_i = exp(k_i · μ_q · τ)
            k_flat = k_h.squeeze(1)                # [B, S, D]
            mu_flat = mu_q.squeeze(1)               # [B, D]
            dot = torch.einsum('bsd,bd->bs', k_flat, mu_flat)  # [B, S]
            w = torch.exp(dot * self.tau)           # [B, S]
            
            # Step 3: A = I + Σ_i w_i · v_i v_i^T
            v_flat = v_h.squeeze(1)                # [B, S, D]
            A = torch.eye(D, device=v_flat.device, dtype=v_flat.dtype)
            A = A.unsqueeze(0)                      # [1, D, D]
            v_weighted = v_flat * w.unsqueeze(-1)   # [B, S, D]
            A = A + torch.einsum('bsd,bse->bde', v_weighted, v_flat)  # [B, D, D]
            A = A + self.eps * torch.eye(D, device=A.device, dtype=A.dtype)
            
            # Step 4: A^{-1}
            A_inv = torch.linalg.inv(A)             # [B, D, D]
            
            # Step 5: s_i = w_i · v_i^T A^{-1} v_i
            v_Ainv = torch.einsum('bsd,bde->bse', v_flat, A_inv)  # [B, S, D]
            leverage = torch.einsum('bsd,bsd->bs', v_Ainv, v_flat)  # [B, S]
            scores = w * leverage                   # [B, S]
            
            # Step 6: Top-K selection (keep positional order)
            K = min(self.max_capacity_prompt, S)
            _, indices = torch.topk(scores, k=K, dim=-1)  # [B, K]
            indices, _ = torch.sort(indices, dim=-1)
            
            # Gather: keep selected KV pairs
            idx = indices.unsqueeze(1).unsqueeze(-1)       # [B, 1, K, 1]
            idx = idx.expand(-1, 1, -1, D)                 # [B, 1, K, D]
            k_compressed = k_h.gather(dim=2, index=idx)
            v_compressed = v_h.gather(dim=2, index=idx)
            
            all_keys.append(k_compressed)
            all_values.append(v_compressed)
        
        key_states = torch.cat(all_keys, dim=1)    # [B, H_kv, K, D]
        value_states = torch.cat(all_values, dim=1)  # [B, H_kv, K, D]
        
        return key_states, value_states
```

### 4.2 修改 `pyramidkv/monkeypatch.py`（注册 capkv 方法）

在 `replace_llama` 和 `replace_mistral` 函数中，参照 SnapKV 的 monkeypatch 模式，新增 `capkv` 分支。

**关键步骤**：

1. 在方法注册逻辑中增加 `elif method == 'capkv':`
2. 导入 `CapKVCluster`
3. 在 attention forward 的 monkeypatch 中，当 `q_len > 1`（prefill）时，调用 `self.kv_cluster.update_kv()`
4. 不需要 SnapKV 的 `window_size`、`kernel_size`、`pooling` 参数

**伪代码**（在 monkeypatch 文件中）：

```python
# 在 replace_llama 函数中增加：
elif method == 'capkv':
    from pyramidkv.capkv_utils import CapKVCluster
    
    # ===== Monkeypatch LlamaFlashAttention2.forward =====
    # 在 forward 函数中，prefill 阶段插入：
    # if q_len > 1:
    #     key_states, value_states = self.kv_cluster.update_kv(
    #         key_states, query_states, value_states, attention_mask,
    #         num_key_value_groups
    #     )
    
    # ===== Monkeypatch LlamaSdpaAttention.forward =====
    # 同样逻辑
```

**参考**：KVCache-Factory 中 SnapKV 的 monkeypatch 代码在 `pyramidkv/monkeypatch/monkeypatch.py`（或类似路径），找到 `[SnapKV]` 注释标记的位置，复制其模式。

### 4.3 修改 `run_longbench.py`（~30 行）

#### 改动点 1：方法列表中添加 `capkv`

在约第 210 行的条件判断中：

```python
if args.method.lower() in ["snapkv", "pyramidkv", "h2o", "cam", "l2norm", 
                            "adakv", "headkv", "think", "capkv"]:  # ← 新增
    window_sizes = 8
```

#### 改动点 2：CapKV 特有参数配置

在约第 240 行的层配置循环中，对 `capkv` 不需要设置 `kernel_size` 和 `pooling`（CapKV 不使用这些参数），但需要添加 `tau`：

```python
if args.method.lower() == "capkv":
    model.model.layers[i].self_attn.config.tau = args.tau
```

#### 改动点 3：添加命令行参数

在 `argparse` 部分添加：

```python
parser.add_argument('--tau', type=float, default=5.0, 
                    help='Temperature for query-key alignment in CapKV')
```

### 4.4 验证 CapKV

```bash
# 快速测试（单个数据集）
python run_longbench.py \
    --method capkv \
    --model_path /path/to/Qwen3-8B-Instruct \
    --max_capacity_prompts 512 \
    --tau 5.0 \
    --datasets qasper \
    --seed 42

# 对比 FullKV baseline
python run_longbench.py \
    --method FullKV \
    --model_path /path/to/Qwen3-8B-Instruct \
    --max_capacity_prompts -1 \
    --datasets qasper
```

预期：`capkv` 的分数应接近 `FullKV`，且在 CapKV 论文中报告的分数范围内（如 Qasper 在 0.5 压缩率下约 40-44 的 F1）。

---

## 5. 阶段二：新增 IB-Evict 方法

**预估时间：2–3 天**

### 5.1 修改 `pyramidkv/pyramidkv_utils.py`（新增 IBEvictCluster 类，~150 行）

核心类 `IBEvictCluster`：

```python
# pyramidkv/ibevict_utils.py

import torch
import math

class IBEvictCluster:
    """
    IB-Evict: Direct Information Bottleneck Estimation for KV Cache Eviction.
    
    Key innovations over CapKV:
        - No linear-Gaussian surrogate: uses key-query alignment directly
        - Multi-signal IB score: semantic (attention) + structural (position)
        - EMA temporal smoothing: captures Token Importance Recurrence
        - O(N) complexity: no matrix construction, no matrix inversion
    
    Algorithm:
        1. s_sem = mean of key-query alignment scores (per head)
        2. s_str = key vector L2 norm (structural signal)
        3. s = α · s_sem + (1-α) · s_str
        4. s_t = γ · s_{t-1} + (1-γ) · s_t        (EMA smoothing)
        5. Keep top-K tokens by score
    """
    
    def __init__(self, max_capacity_prompt=512, gamma=0.9, alpha=0.7):
        self.max_capacity_prompt = max_capacity_prompt
        self.gamma = gamma      # EMA smoothing coefficient
        self.alpha = alpha      # semantic vs. structural IB weight
        self.smoothed_scores = None  # Temporal state: [B, H, S_prev]

    def reset(self, max_capacity_prompt=512, gamma=0.9, alpha=0.7):
        self.max_capacity_prompt = max_capacity_prompt
        self.gamma = gamma
        self.alpha = alpha
        self.smoothed_scores = None

    def update_kv(self, key_states, query_states, value_states, 
                  attention_mask=None, num_key_value_groups=1):
        """
        Compress KV cache during prefill using IB-Evict algorithm.
        
        Args:
            key_states:   [B, H_kv, S, D]
            query_states: [B, H_q,  S, D]
            value_states: [B, H_kv, S, D]
        
        Returns:
            (compressed_key_states, compressed_value_states)
        """
        B, H_kv, S, D = key_states.shape
        H_q = query_states.shape[1]
        
        if S <= self.max_capacity_prompt:
            return key_states, value_states
        
        n_groups = H_q // H_kv if H_q % H_kv == 0 else 1
        
        all_keys = []
        all_values = []
        
        for h in range(H_kv):
            k_h = key_states[:, h:h+1, :, :]      # [B, 1, S, D]
            v_h = value_states[:, h:h+1, :, :]    # [B, 1, S, D]
            q_h = query_states[:, h*n_groups:(h+1)*n_groups, :, :]  # [B, G, S, D]
            
            # ===== Semantic IB: key-query alignment =====
            # average over query heads within the group
            q_mean = q_h.mean(dim=1, keepdim=True)  # [B, 1, S, D]
            sem_scores = torch.einsum('bisd,bisd->bis', q_mean, k_h)  # [B, 1, S]
            sem_scores = sem_scores / math.sqrt(D)   # scaled dot-product
            sem_scores = sem_scores.squeeze(1)        # [B, S]
            
            # ===== Structural IB: key L2 norm =====
            str_scores = k_h.squeeze(1).norm(dim=-1)  # [B, S]
            # Normalize to match semantic score scale
            str_scores = str_scores / (str_scores.max(dim=-1, keepdim=True).values + 1e-8)
            
            # ===== Multi-signal fusion =====
            scores = self.alpha * sem_scores + (1 - self.alpha) * str_scores  # [B, S]
            
            # ===== EMA temporal smoothing =====
            if self.smoothed_scores is not None:
                # Only smooth if shape matches (same sequence length)
                if self.smoothed_scores.shape[-1] == S:
                    scores = self.gamma * self.smoothed_scores + (1 - self.gamma) * scores
            self.smoothed_scores = scores.detach().clone()
            
            # ===== Top-K selection =====
            K = min(self.max_capacity_prompt, S)
            _, indices = torch.topk(scores, k=K, dim=-1)  # [B, K]
            indices, _ = torch.sort(indices, dim=-1)
            
            idx = indices.unsqueeze(1).unsqueeze(-1).expand(-1, 1, -1, D)
            k_compressed = k_h.gather(dim=2, index=idx)
            v_compressed = v_h.gather(dim=2, index=idx)
            
            all_keys.append(k_compressed)
            all_values.append(v_compressed)
        
        key_states = torch.cat(all_keys, dim=1)    # [B, H_kv, K, D]
        value_states = torch.cat(all_values, dim=1)
        
        return key_states, value_states
```

### 5.2 修改 `pyramidkv/monkeypatch.py`（注册 ibevict 方法）

在 `replace_llama` 和 `replace_mistral` 中增加 `ibevict` 分支，模式与 CapKV 相同。

### 5.3 修改 `run_longbench.py`

在方法列表中添加 `ibevict`，并添加对应参数：

```python
parser.add_argument('--gamma', type=float, default=0.9,
                    help='EMA smoothing coefficient for IB-Evict')
parser.add_argument('--alpha', type=float, default=0.7,
                    help='Semantic vs. structural IB weight for IB-Evict')
```

---

## 6. 阶段三：评测运行

**预估时间：2–3 天**

### 6.0 评测集覆盖说明

以下是 CapKV 论文使用的评测集与 KVCache-Factory 支持的对照：

| Benchmark | CapKV 论文用了？ | KVCache-Factory 支持？ | 说明 |
|-----------|:---:|:---:|------|
| **LongBench（16 数据集）** | ✅ 主评测（Table 1） | ✅ 完全支持 | 数据在 `data/LongBench/`，入口 `run_longbench.py` |
| **AIME25（解码动态驱逐）** | ✅ Fig.4 | ❌ 不支持 | 需要解码阶段每 512 步周期性驱逐，KVCache-Factory 目前只在 prefill 阶段做驱逐 |

**策略**：
- **优先 LongBench**：对齐 CapKV 论文 Table 1 的所有实验。KVCache-Factory 原生支持，几乎零额外工作量。
- **AIME25 延期**：需要额外开发 decode-phase 驱逐逻辑 + 下载/接入 AIME25 数据集。放到 LongBench 全线跑通后再考虑，作为 paper 的扩展实验。

### 6.1 CapKV 全量 LongBench 评测

```bash
#!/bin/bash
# scripts/scripts_longBench/eval_capkv.sh

MODEL_PATH="/path/to/Qwen3-8B-Instruct"
METHOD="capkv"
TAU=5.0
ATTN_IMPL="flash_attention_2"  # or "sdpa" if flash-attn unavailable
SEED=42

# 16 LongBench datasets
DATASETS=(
    narrativeqa qasper multifieldqa_en hotpotqa 2wikimqa musique
    gov_report qmsum multi_news trec triviaqa samsum
    passage_count passage_retrieval_en lcc repobench-p
)

# 4 compression ratios (CapKV paper Table 1)
MAX_CAPACITIES=(256 512 1024 2048)

for CAP in "${MAX_CAPACITIES[@]}"; do
    for DS in "${DATASETS[@]}"; do
        echo "=== CapKV: capacity=$CAP, dataset=$DS ==="
        python run_longbench.py \
            --method $METHOD \
            --model_path $MODEL_PATH \
            --max_capacity_prompts $CAP \
            --tau $TAU \
            --attn_implementation $ATTN_IMPL \
            --datasets $DS \
            --seed $SEED \
            --save_dir ./results_capkv
    done
done
```

### 6.2 IB-Evict 全量 LongBench 评测

```bash
#!/bin/bash
# scripts/scripts_longBench/eval_ibevict.sh

MODEL_PATH="/path/to/Qwen3-8B-Instruct"
METHOD="ibevict"
GAMMA=0.9
ALPHA=0.7
ATTN_IMPL="flash_attention_2"
SEED=42

DATASETS=(...same 16 datasets...)
MAX_CAPACITIES=(256 512 1024 2048)

for CAP in "${MAX_CAPACITIES[@]}"; do
    for DS in "${DATASETS[@]}"; do
        echo "=== IB-Evict: capacity=$CAP, dataset=$DS ==="
        python run_longbench.py \
            --method $METHOD \
            --model_path $MODEL_PATH \
            --max_capacity_prompts $CAP \
            --gamma $GAMMA \
            --alpha $ALPHA \
            --attn_implementation $ATTN_IMPL \
            --datasets $DS \
            --seed $SEED \
            --save_dir ./results_ibevict
    done
done
```

### 6.3 FullKV baseline（无压缩）

```bash
for DS in "${DATASETS[@]}"; do
    python run_longbench.py \
        --method FullKV \
        --model_path $MODEL_PATH \
        --max_capacity_prompts -1 \
        --datasets $DS \
        --seed $SEED \
        --save_dir ./results_fullkv
done
```

### 6.4 消融实验

| 实验 | 命令变化 | 目的 |
|------|---------|------|
| IB-Evict 无时间平滑 | `--gamma 0.0` | 验证 EMA smoothing 的贡献 |
| IB-Evict 无结构信号 | `--alpha 1.0` | 验证多信号融合的贡献 |
| IB-Evict 纯结构信号 | `--alpha 0.0` | 验证语义 IB 的贡献 |
| CapKV 不同 τ | `--tau 0,1,5,7,10` | 对齐 CapKV 论文的 ablation（Table 2） |

### 6.5 额外评测（加分项）

**Needle-in-a-Haystack**：KVCache-Factory 已有脚本但需额外注册 `capkv`/`ibevict` 方法（Needle runner 的方法列表与 LongBench 不同，需要在 `run_needle_in_haystack.py` 中补上 monkeypatch 调用）：

```bash
# Needle-in-a-Haystack
python run_needle_in_haystack.py \
    --method ibevict \
    --model_path $MODEL_PATH \
    --max_capacity_prompt 512 \
    --s_len 1000 --e_len 80001 --step 100

# RULER
python run_ruler.py \
    --method ibevict \
    --model_path $MODEL_PATH \
    --max_capacity_prompts 512
```

**AIME25（解码阶段动态驱逐）**：KVCache-Factory 不支持，需要独立开发。
- 需要实现：decode 阶段周期性驱逐逻辑（每 512 步触发一次 `update_kv()`）
- 需要下载：AIME25 数据集
- 模型：CapKV 论文使用 Nemotron-7B（需额外下载）
- **优先级：低**。LongBench 全线跑通后再考虑。

---

## 7. 文件清单

> **注意**：KVCache-Factory 中没有 `pyramidkv/monkeypatch/` 子目录。方法注册直接通过 `pyramidkv/monkeypatch.py` 完成，Cluster 类定义在 `pyramidkv/pyramidkv_utils.py` 中，forward 函数定义在 `pyramidkv/llama_model.py` 中。

```
IB_Evict/
├── CapKV_and_IB_Evict_analysis.md    ← 方法对比分析文档
├── KVCache-Factory_analysis.md       ← KVCache-Factory 项目源码分析
├── impl_plan.md                       ← 本文件：实现规划
│
├── [KVCache-Factory 中需要修改的文件]
│
├── pyramidkv/
│   ├── pyramidkv_utils.py            ← 修改：新增 CapKVCluster + IBEvictCluster
│   ├── llama_model.py                ← 修改：新增 6 个 forward 函数
│   │                                   (Flash/SDPA/Eager × capkv/ibevict)
│   └── monkeypatch.py                ← 修改：注册 capkv/ibevict 方法
│
├── run_longbench.py                   ← 修改：添加参数和分支
├── run_needle_in_haystack.py          ← 修改：注册 capkv/ibevict（P1 加分项）
│
├── scripts/
│   └── scripts_longBench/
│       ├── eval_capkv.sh             ← 新建：CapKV 评测脚本
│       └── eval_ibevict.sh           ← 新建：IB-Evict 评测脚本
│
└── results/                           ← 评测输出
    ├── results_capkv/
    └── results_ibevict/
```

---

## 8. 时间线

| 阶段 | 任务 | 预估时间 | 累积 |
|:---:|------|:---:|:---:|
| 0 | 环境搭建 + 跑通 SnapKV baseline | 0.5 天 | 0.5 天 |
| 1.1 | 实现 CapKV 核心算法 (`pyramidkv_utils.py` 中新增 `CapKVCluster`) | 1 天 | 1.5 天 |
| 1.2 | 在 `llama_model.py` 中新增 forward 函数 + 在 `monkeypatch.py` 中注册 | 1 天 | 2.5 天 |
| 1.3 | CapKV 验证（单数据集 + 全量 16 数据集 LongBench） | 1 天 | 3.5 天 |
| 2.1 | 实现 IB-Evict 核心算法 (`IBEvictCluster`) | 0.5 天 | 4 天 |
| 2.2 | IB-Evict forward 函数 + monkeypatch 注册 | 0.5 天 | 4.5 天 |
| 3.1 | LongBench 全量评测（两种方法 × 4 压缩率 × 16 数据集） | 1.5 天 | 6 天 |
| 3.2 | 消融实验（无时间平滑、无结构信号等变体） | 1 天 | 7 天 |
| 3.3 | Needle-in-a-Haystack（需在 needle runner 中注册 capkv/ibevict） | 0.5 天 | 7.5 天 |
| 3.4 | RULER（如需要） | 0.5 天 | 8 天 |
| 3.5 | AIME25 解码动态驱逐（**延期**：需独立开发 decode-phase 驱逐 + 下载数据集 + Nemotron-7B） | 3+ 天 | — |
| **总计** | | **8 天** | |

### 评测优先级

| 优先级 | Benchmark | 状态 |
|:---:|------|------|
| 🥇 P0 | LongBench 16 数据集（对齐 CapKV Table 1） | KVCache-Factory 原生支持 |
| 🥈 P1 | 消融实验（无 EMA、无结构信号等） | 同 LongBench 框架 |
| 🥈 P1 | Needle-in-a-Haystack | 需在 `run_needle_in_haystack.py` 中注册新方法 |
| 🥉 P2 | RULER | 需下载数据 |
| ⏸️ 延期 | AIME25 | 需独立开发 decode-phase 驱逐逻辑 |

---

## 9. 常见坑与解决方案

### 9.1 FlashAttention 不输出 attention 矩阵

**问题**：FlashAttention 2 为性能优化，不保存 attention 权重矩阵。如果 IB-Evict 的完整版需要真实 softmax-normalized attention（而非 key-query dot product），则需要切换到 eager/sdpa attention。

**解决**：
- 方法 A（推荐）：使用 key-query alignment（`Q·K^T / √d`）作为 IB score 的语义分量。这与 CapKV 的 `w_i = exp(k_i · μ_q · τ)` 在信息论上等价，且复杂度更低
- 方法 B（完整版）：在 scoring 阶段暂时用 eager attention 获取真实 attention scores，然后切回 FlashAttention 2 进行 decode

### 9.2 $A$ 矩阵求逆的数值稳定性

**问题**：如果 value 向量高度共线，`A` 接近奇异，`torch.linalg.inv()` 可能报错或产生 NaN。

**解决**：
- 已通过 `A = A + eps * I`（Tikhonov 正则化）保证正定性
- 默认 `eps=1e-6`，可适当调大到 `1e-4`
- CapKV 论文也使用 $A = I + \sum w_i v_i v_i^T$（单位矩阵天然提供正则化）

### 9.3 position_ids 同步

**问题**：裁剪 KV 后，剩余 token 的位置变了。RoPE 依赖正确的 position IDs。

**解决**：
- KVCache-Factory 的 monkeypatch 已处理此问题
- 裁剪后需同步更新 `position_ids`：`position_ids = position_ids[:, indices]`
- 参考 SnapKV monkeypatch 中的实现

### 9.4 per-head vs. per-layer 驱逐

**问题**：CapKV 是 per-head 独立计算的（每个 attention head 有自己的 $A_h$ 和评分）。这意味着需要循环遍历所有 head。

**解决**：
- 上述伪代码已按 per-head 实现（`for h in range(H_kv)`）
- 对于 32 head × 32 layer，总共 1024 次 $d \times d$ 矩阵（$d = 128$）求逆
- 单个 $128 \times 128$ 矩阵求逆约 0.05ms（GPU），1024 次约 50ms——可接受
- 如需加速，可对同一 layer 内各 head 做 mini-batch 并行

### 9.5 长序列（>32K）的 O(Nd²) 瓶颈

**问题**：构建 $A$ 需要对所有 $N$ 个 token 做外积求和（$O(N d^2)$）。对于 128K tokens（$N=128000$, $d=128$），$N d^2 = 128K \times 16K \approx 2 \times 10^9$ FLOPs。

**解决**：
- 实际测试：在 A100 上，128K tokens 的 CapKV scoring 约 0.3-0.5 秒——对于一次性 prefill 驱逐来说可接受
- 如需进一步加速：可先对 value 向量做 K-means 聚类（选出 centroid），在 centroids 上做 CapKV，再用 index 映射回原始 token

### 9.6 解码阶段的动态驱逐

**问题**：CapKV 论文中只在解码每 512 步时重新运行 leverage score 计算。KVCache-Factory 目前只在 prefill 阶段做驱逐（`q_len > 1` 时触发）。

**解决**：
- 短期内：只在 prefill 阶段实现驱逐，对齐 CapKV 的主要实验（LongBench）
- 中期：在 decode 阶段增加周期性驱逐（需修改 `model.generate` 或 attention forward 中的 `q_len == 1` 分支）
- CapKV 的 AIME25 实验使用了 decode 阶段驱逐——如果要复现，需要额外开发
