# KV Cache 优化领域分类综述

> 基于 5 篇核心综述论文的系统性总结，为 IB-Evict 项目提供领域全景图与定位参考。

**参考论文**：
- Li et al., *A Survey on Large Language Model Acceleration based on KV Cache Management*, TMLR 2025
- Xu & Singh, *KV Cache Optimization Strategies for Scalable and Efficient LLM Inference*, arXiv 2026
- Jiang et al., *Towards Efficient LLM Serving: A Survey on System-Aware KV Cache Optimization*, ACL 2026
- Hu et al., *面向大语言模型推理的KV缓存压缩方法综述*, 计算机研究与发展 2026
- *KV Cache Compression for Inference Efficiency in LLMs: A Review*, arXiv 2025

---

## 目录

1. [背景：为什么 KV Cache 成为瓶颈](#1-背景为什么-kv-cache-成为瓶颈)
2. [维度一：按优化粒度分三层（Li et al., TMLR 2025）](#2-维度一按优化粒度分三层li-et-al-tmlr-2025)
3. [维度二：按技术路线分五大方向（Xu & Singh, 2026）](#3-维度二按技术路线分五大方向xu--singh-2026)
4. [维度三：按系统行为分三类（Jiang et al., ACL 2026）](#4-维度三按系统行为分三类jiang-et-al-acl-2026)
5. [Hu et al. 的五分类法（中文综述，CRAD 2026）](#5-hu-et-al-的五分类法中文综述crad-2026)
6. [统一框架与 IB-Evict 定位](#6-统一框架与-ib-evict-定位)
7. [参考文献与推荐阅读](#7-参考文献与推荐阅读)

---

## 1. 背景：为什么 KV Cache 成为瓶颈

在 Transformer 的自回归生成过程中，每个新 token 需要与所有历史 token 做注意力计算。为了避免重复计算，推理时会将已计算过的 Key (K) 和 Value (V) 向量缓存下来——这就是 KV Cache。

**问题**：KV Cache 的内存占用随上下文长度线性增长。对于 LLaMA-13B 模型，每个 token 的 KV Cache 约 800 KB。在 128K 上下文下，仅 KV Cache 就需要约 100 GB 显存，远超 GPU 物理内存。

KV Cache 大小的计算公式：

$$\text{KV}_{\text{per token}} = 2 \times H \times D \times L \times B$$

$$\text{KV}_{\text{cache size}} = \text{KV}_{\text{per token}} \times \text{ContextLength}$$

其中 $H$ 为注意力头数，$D$ 为每头维度，$L$ 为层数，$B$ 为每元素字节数（FP16 为 2）。

---

## 2. 维度一：按优化粒度分三层（Li et al., TMLR 2025）

这是目前最全面、最系统的分类框架。Li et al. 将 KV Cache 优化策略按粒度从细到粗分为三个层次：

```
┌──────────────────────────────────────────────────────────────────┐
│                       KV Cache 优化                               │
├────────────────────┬────────────────────┬────────────────────────┤
│    Token-Level     │    Model-Level     │     System-Level       │
│   （令牌级/细粒度）  │   （模型级/架构层）   │    （系统级/粗粒度）      │
│                    │                    │                        │
│  不改变模型架构，     │  修改模型架构来      │  改变运行时的内存管理、    │
│  在 token 粒度上    │  从根本上减少        │  调度和硬件利用方式        │
│  决定保留/丢弃/压缩  │  KV cache 大小      │                        │
└────────────────────┴────────────────────┴────────────────────────┘
```

### 2.1 Token-Level（令牌级优化）

最细粒度，关注在的层次**。

| 子类别 | 核心思想 | 代表方法 | 年份 | 备注 |
|--------|---------|---------|------|------|
| **KV Cache Selection**（选择/驱逐） | 根据重要性分数保留/驱逐 token 的 KV 对 | **H2O**（累积 attention 分数）| NeurIPS 2023 | IB-Evict 的核心对比方法；保留 "heavy hitter" + 最近 token |
| | | **SnapKV**（投票机制）| 2024 | 用 observation window 中的 token 投票选出重要 prefix token |
| | | **StreamingLLM**（attention sink）| 2024 | 保留初始 token + 最近 token 的滑动窗口 |
| | | **NACL**（单次批量驱逐）| 2024 | Proxy-token 打分 + 随机驱逐，减少频繁驱逐开销 |
| | | **RocketKV** | 2025 | 粗粒度筛选 + 细粒度重建 |
| | | **InfiniGen** | 2024 | 动态 KV cache 管理 |
| | | **Ada-KV** | 2025 | 自适应预算分配 |
| **Budget Allocation**（预算分配） | 不同层/头分配不同的 cache 预算 | **ZigZagKV** | 2025 | 基于注意力不确定性的动态预算分配 |
| | | **PyramidInfer** | 2024 | 层级上下文压缩，浅层保留更多、深层保留更少 |
| | | **Ada-KV** | 2025 | 自适应层间预算分配 |
| **KV Cache Merging**（合并） | 相似 token 的 KV 合并为少量代表 | **TOVA**（Token Omission Via Attention）| 2024 | |
| | | **D2O**（Dynamic Dual Oracle）| 2024 | |
| | | **CaM**（Cache Merge）| 2024 | |
| **KV Cache Quantization**（量化） | KV 从 FP16 → INT4/INT2 低位存储 | **KIVI**（2-bit 量化）| 2024 | 区分 Key/Value 的量化策略；per-channel K + per-token V |
| | | **KVQuant**（非均匀量化）| NeurIPS 2024 | 非均匀量化 + per-channel + pre-RoPE |
| | | **AsymKV** | 2025 | 非对称层向量化 |
| | | **QAQ**（质量感知量化）| 2024 | 10x 压缩比 |
| | | **AlignedKV** | 2025 | 精度对齐的自适应量化 |
| **Low-Rank Decomposition**（低秩分解） | 用低秩矩阵近似 K 和 V | SVD-based 方法 | — | PCA/KL 分解等 |
| | | **xKV**（Cross-Layer SVD）| 2025 | 跨层共享低秩基 |

**技术对比（关键）**：

| 方法 | Importance 指标 | 驱逐时机 | 是否训练 | 压缩率 |
|------|----------------|---------|---------|--------|
| H2O | 累积 attention score | 逐步 (step-wise) | 否 | ~5x (保留20%) |
| SnapKV | Observation window 投票 | Prefill 阶段一次性 | 否 | 可变 |
| NACL | Proxy-token attention | 一次性批量 | 否 | 可变 |
| StreamingLLM | 位置 (初始+最近) | 固定规则 | 否 | 可变 |
| Ada-KV | 自适应 | 动态 | 否 | 自适应 |

### 2.2 Model-Level（模型级/架构层优化）

通过**改变模型架构设计**来从根本上减少 KV cache 大小。这类方法的优势是精度损失最小，但**需要重新训练或微调模型**。

| 子类别 | 核心思想 | 代表方法 | 效果 |
|--------|---------|---------|------|
| **Attention Head Sharing**（注意力头共享） | 多个 query head 共享同一组 KV head | **MQA**（Multi-Query Attention）| 所有 head 共享 1 个 KV head，KV 减少 h 倍 |
| | | **GQA**（Grouped-Query Attention）| 分组共享，LLaMA 2/3、Mistral 已采用 |
| **Cross-Layer KV Sharing**（跨层共享） | 相邻层之间共享 KV | **CLA**（Cross-Layer Attention）| 额外 2× 压缩 |
| | | **KV Sharer** | 异质跨层共享，不同层共享模式可不同 |
| **Non-Transformer Architectures**（非 Transformer 架构） | 用线性复杂度替代 O(N²) 自注意力 | **Mamba / Mamba-2**（SSM 状态空间模型）| O(N) 复杂度 |
| | | **RWKV** | 线性注意力 + RNN 式状态 |
| | | **Linear Attention** | 核方法近似 |
| | | **RetNet** | 多尺度 retention |
| **Attention Head Pruning**（头剪枝） | 删除贡献最小的注意力头 | — | 直接减少 KV 存储量 |
| **Multi-Head → Multi-Head Latent Attention** | 低秩压缩 KV 投影 | **MLA**（DeepSeek-V2/V3）| 大幅减少 KV cache，已工程验证 |

### 2.3 System-Level（系统级优化）

最粗粒度，关注**运行时系统**如何管理 KV cache 的存储、传输和调度。

| 子类别 | 核心思想 | 代表方法 |
|--------|---------|---------|
| **Memory Management**（分页内存管理） | 类似 OS 虚拟内存，将 KV cache 分成固定大小的 block | **PagedAttention / vLLM**（SOSP 2023）— 几乎零内存浪费 |
| | | **vAttention** — 无需 PagedAttention 的动态内存管理 |
| **Memory Hierarchy Orchestration**（存储层级编排） | GPU HBM → CPU DRAM → SSD 多级存储 | **FlexGen**（ICML 2023）— GPU+CPU+SSD 三级 |
| | | **InfiniGen** — 动态 offloading |
| | | **Oneiros** — 利用 GH200 高带宽 CPU-GPU 互联 |
| | | **CLO** — 零拷贝传输引擎 |
| | | **INF2** — 计算型 SSD (CSD) |
| **KV-centric Scheduling**（KV 感知调度） | 根据 KV cache 占用情况做请求调度 | **LayerKV** — 层感知 KV 管理 |
| | | **Mooncake** — KV cache 为中心的架构 |
| | | **LoongServe** — 弹性序列并行 |
| **Pipelining & Overlapping**（流水线/计算重叠） | KV 加载与注意力计算重叠 | **AsyncKV** — 异步 KV prefetch |
| | | **FastDecode** |
| | | **CachedAttention** |
| **Disaggregated Inference**（分离式推理） | Prefill 和 Decoding 部署在不同 GPU 上 | **Splitwise** |
| | | **DistServe** |

---

## 3. 维度二：按技术路线分五大方向（Xu & Singh, 2026）

Xu & Singh 提供了一个更面向**工程实践**的分类，并给出了每种方法最适合的部署场景。

```
                         KV Cache 优化策略
                              │
       ┌──────────┬───────────┼───────────┬──────────┐
       ▼          ▼           ▼           ▼          ▼
   Cache       Cache       Hybrid       Novel    Combination
  Eviction   Compression   Memory      Attention  Strategies
  （驱逐）    （压缩/量化）  （混合存储）  （新注意力） （组合策略）
```

### 3.1 五大方向对比

| 方向 | 核心做法 | 主要收益 | 主要代价 | 代表方法 |
|------|---------|---------|---------|---------|
| **Cache Eviction** | 丢弃不重要的 token | 内存↓、延迟↓ | 可能损失精度 | H2O, SnapKV, NACL, RocketKV, Ada-KV |
| **Cache Compression** | KV 量化到 2-4 bit | KV size 大幅↓ | 量化/反量化开销、精度↓ | KIVI, KVQuant, MiniCache, PALU |
| **Hybrid Memory** | 将 KV 放到 CPU/SSD，用时分块加载 | 突破 GPU 物理限制，精度无损 | PCIe 带宽瓶颈，延迟↑ | PagedAttention, InfiniGen, Oneiros, CLO, INF2 |
| **Novel Attention** | 用线性/对数复杂度代替 O(N²) | 从根本上解决扩展性 | 需重新训练，精度可能不及 softmax attention | Linear Attention, Log-Linear, Local Linear, KIMI |
| **Combination** | 同时使用驱逐+量化+offloading | 各取所长，效果>单一方法 | 工程复杂度高，难调优 | FlexGen, Q-Hitter, ShadowKV, TailorKV |

### 3.2 部署场景推荐

| 部署场景 | 推荐策略 | 原因 |
|---------|---------|------|
| 🚀 超长上下文（>1M tokens）| Eviction + Compression 组合 | 压缩比最高，如 RocketKV, KVzip, ShadowKV |
| 🏢 高吞吐数据中心 | Hybrid Memory | 精度无损，适合多租户并发 |
| 📱 边缘设备 / 消费级 GPU | 组合策略 | VRAM 极度受限，需多方优化 |
| 🎯 精度关键任务 | Hybrid Memory | 不损失 token，精度无损 |
| 🔄 多轮对话 | Eviction + 最近 token 保留 | 对最近上下文敏感 |

### 3.3 各方向详细方法

**Cache Eviction（驱逐）— IB-Evict 所在方向**：
- **H2O**：基于累积 attention score 的 heavy hitter 检测，动态保留 recent + H2 token
- **SnapKV**：observation window 投票选出重要 prefix token
- **NACL**：Proxy-token 打分 + 概率驱逐，单次批量操作
- **RocketKV**：粗粒度筛选 + 细粒度重建，两阶段驱逐
- **Ada-KV**：自适应层间预算分配
- **HashEvict**：基于哈希的 token 重要性估计
- **MorphKV**：形态学分析驱逐

**Cache Compression（压缩/量化）**：
- **KIVI**：2-bit 不对称量化（Key per-channel, Value per-token），即插即用
- **KVQuant**：非均匀量化 + Pre-RoPE 量化 + per-channel，支持 3-bit
- **MiniCache**：紧凑 KV cache 表示
- **PALU**：低秩 + 量化组合

**Hybrid Memory（混合存储）**：
- **PagedAttention / vLLM**：分页内存管理，near-zero waste
- **InfiniGen**：动态 offloading
- **Oneiros**：利用 NVIDIA GH200 的 CPU-GPU 高带宽互联
- **CLO**：零拷贝传输 + 定制 CUDA kernel
- **INF2**：计算型 SSD (CSD) 上做 KV 操作
- **LayerKV**：层感知的 KV 放置策略

**Novel Attention（新注意力机制）**：
- **Linear Attention**：用核函数近似 softmax，实现 O(N) 复杂度
- **Log-Linear Attention**：O(N log N) 复杂度
- **Local Linear Attention**：局部线性注意力
- **KIMI Attention**：键值无关的线性注意力

**Combination（组合策略）**：
- **FlexGen**：offloading + 量化 + 大 batch，单 GPU 跑 175B 模型
- **Q-Hitter**：H2O 驱逐 + 量化，驱逐的 token 也量化保留
- **ShadowKV**：粗粒度驱逐 + 细粒度低秩重建
- **TailorKV**：多策略自适应组合

---

## 4. 维度三：按系统行为分三类（Jiang et al., ACL 2026）

Jiang et al. 提出的 **sKis**（System-aware KV infrastructure for serving）框架，从系统运行行为角度分类：

```
                    sKis 框架
                        │
        ┌───────────────┼───────────────┐
        ▼               ▼               ▼
   KV-centric      Pipelining &     Hardware-aware
   Scheduling      Overlapping      Execution
   (KV感知调度)    (流水线重叠)      (硬件感知执行)
        │               │               │
   ┌────┴────┐    ┌────┴────┐    ┌────┴────┐
   ▼         ▼    ▼         ▼    ▼         ▼
 Request-  KV     GPU     CPU   Disagg-  Compute
  level   Reuse  Prefetch Offload regated  Offload
 调度    感知    预取     流水线  推理分离  卸载
```

### 4.1 KV-centric Scheduling（KV 感知调度）

根据 KV cache 的**实际占用情况**来调度推理请求，而非仅看计算资源：

| 方法 | 调度粒度 | 核心思路 |
|------|---------|---------|
| **LayerKV** | Request-level + Layer-aware | 按层管理 KV cache，调度时考虑每层的 KV 需求 |
| **Mooncake** | KV reuse-aware | KV cache 为中心的解耦架构 |
| **LoongServe** | Elastic sequence parallelism | 弹性序列并行 |
| **TetriInfer** | Request-level | 三元调度（prefill/decode/KV） |
| **RadixAttention** | Prefix-aware | 基于前缀树的 KV 复用 |
| **Loki** | Request-level | 动态区分关键/非关键 KV 块 |

### 4.2 Pipelining & Overlapping（流水线/计算重叠）

让 KV cache 的**传输与计算并行**，隐藏 I/O 延迟：

| 方法 | 重叠对象 | 核心思路 |
|------|---------|---------|
| **AsyncKV** | GPU KV prefetch ↔ Attention compute | 异步预取下一批 KV |
| **FastDecode** | KV loading ↔ Decoding | 解码阶段重叠 |
| **CachedAttention** | KV load ↔ Attention | 分块加载与计算并行 |
| **KVPR** | KV prefetch + recomputation | 预测性 KV 预取 |
| **PRESERVE** | KV preservation + compute | 保留与计算的协同 |
| **Neo** | CPU-GPU overlap | CPU 辅助 KV 处理 |

### 4.3 Hardware-aware Execution（硬件感知执行）

针对特定硬件拓扑优化 KV cache 的**放置与计算**：

| 子类别 | 核心思路 | 代表方法 |
|--------|---------|---------|
| **Disaggregated Inference** | Prefill（计算密集）和 Decode（内存密集）分离到不同 GPU | Splitwise, DistServe, Mooncake, DéjàVu, Infinite-LLM |
| **Compute Offloading** | 将 KV 相关计算卸载到 CPU/CSD | FlexGen, MagicPIG, PAPI, TwinPilots, Neo, CComp |

---

## 5. Hu et al. 的五分类法（中文综述，CRAD 2026）

Hu et al.（清华大学）发表在 CCF-A 中文期刊《计算机研究与发展》上的综述，从**压缩策略**角度分为五类：

| 类别 | 核心做法 | 代表方法 | 与英文文献的对应 |
|------|---------|---------|----------------|
| **Merge-based**（合并）| 将相似 token 的 KV 合并为一个 | TOVA, D2O, CaM | Li et al. 的 KV Cache Merging |
| **Quantization-based**（量化）| KV 值低位量化（2-8 bit） | KIVI, KVQuant, AsymKV | Li et al. 的 KV Cache Quantization |
| **Token Eviction-based**（驱逐）| 选择性删除不重要 token 的 KV | H2O, SnapKV, StreamingLLM | Li et al. 的 KV Cache Selection |
| **Sharing-based**（共享）| 多头或跨层共享 KV | GQA, MQA, CLA | Li et al. 的 Model-Level |
| **Attention Head Pruning**（头剪枝）| 删除不重要的注意力头 | — | Li et al. 的 Model-Level |

---

## 6. 统一框架与 IB-Evict 定位

### 6.1 统一框架

综合上述四篇综述的分类体系，KV Cache 优化可以统一为 **"三维度 × 多层次"** 框架：

```
                              KV Cache 优化全景
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         ▼                         ▼
    优化粒度                      技术路线                    系统视角
   (Li et al.)               (Xu & Singh / Hu)          (Jiang et al.)
          │                         │                         │
   ┌──────┼──────┐           ┌──────┼──────┐           ┌──────┼──────┐
   ▼      ▼      ▼           ▼      ▼      ▼           ▼      ▼      ▼
 Token  Model  System     Evict  Compr  Hybrid     Sched  Pipe  HW-Aware
  Level  Level Level      (驱逐) (压缩) (混合)     (调度) (流水) (硬件)
   │       │       │        │       │       │        │       │       │
   ├─选择  ├─MQA  ├─分页    │  ★IB-Evict 在此  │        │       │       │
   ├─量化  ├─GQA  ├─多级    │       │       │        │       │       │
   ├─合并  ├─CLA  ├─调度    │       │       │        │       │       │
   ├─低秩  ├─剪枝 ├─流水    │       │       │        │       │       │
   └─预算  └─MLA  └─卸载    │       │       │        │       │       │
```

### 6.2 IB-Evict 的精确位置

```
IB-Evict = Token-Level × Cache Eviction（驱逐）

具体来说：
┌─────────────────────────────────────────────────────────────┐
│  IB-Evict 属于 Token-Level → KV Cache Selection/Eviction   │
│                                                             │
│  核心问题：用什么指标判断 token 的 KV 是否该保留？           │
│                                                             │
│  ★ H2O 的做法：累积 attention score                         │
│  ★ SnapKV 的做法：observation window 投票                   │
│  ★ IB-Evict 的做法：直接用 Information Bottleneck (IB)      │
│    估计每个 token 的互信息 (MI)，无需 surrogate             │
│                                                             │
│  差异化优势：                                               │
│  • 直接方案 vs H2O 的间接 surrogate（attention score）      │
│  • training-free vs 需训练的架构级方法（GQA/MLA）           │
│  • O(N) 复杂度 vs CapKV 的 O(Nd² + d³)                     │
│  • 多信号融合（attention + time-smoothing + K/V 不对称）    │
└─────────────────────────────────────────────────────────────┘
```

### 6.3 与主要竞品的关系

| 方法 | 类别 | 重要性指标 | 与 IB-Evict 的关系 |
|------|------|-----------|-------------------|
| **H2O** (NeurIPS 2023) | Token-Level → Eviction | 累积 attention score | 🔴 核心竞品，surrogate 式方法的代表 |
| **CapKV** (arXiv 2025) | Token-Level → Eviction | 线性-Gaussian surrogate + leverage scores | 🔴 直接竞品，O(Nd²+d³) |
| **SnapKV** (2024) | Token-Level → Eviction | Observation window voting | 🟡 不同思路，关注 prefill 阶段压缩 |
| **StreamingLLM** (2024) | Token-Level → Eviction | 位置启发式（初始+最近） | 🟢 互补，简单 baseline |
| **KIVI** (2024) | Token-Level → Quantization | 无（量化所有 token） | 🟢 可结合：IB-Evict 驱逐 + KIVI 量化剩余 |
| **PagedAttention** (SOSP 2023) | System-Level → Memory | N/A（内存管理） | 🟢 可结合：IB-Evict 减少总量 + PagedAttention 高效管理 |
| **GQA/MLA** | Model-Level → Architecture | N/A（架构修改） | 🔵 正交方向，可叠加 |

---

## 7. 参考文献与推荐阅读

### 核心综述（已收录于 `papers/kv_cache_survey/`）

| # | 论文 | 推荐理由 |
|---|------|---------|
| 1 | **Li et al., TMLR 2025** | ⭐⭐⭐ 最全面，必读。三层分类 + 多模态 benchmark |
| 2 | **Xu & Singh, 2026** | ⭐⭐⭐ Eviction 方向详解（3.1节），含部署场景推荐 |
| 3 | **Jiang et al., ACL 2026** | ⭐⭐ 系统层视角，disaggregated inference 等 |
| 4 | **Hu et al., CRAD 2026** | ⭐⭐ 中文快速入门，五分类法 |
| 5 | **KV Cache Compression Review, 2025** | ⭐⭐ 量化/选择/注意力压缩三分类 |

### IB-Evict 直接相关的必读论文（非综述）

| 论文 | 关键点 |
|------|--------|
| **H2O** (Zhang et al., NeurIPS 2023) | Eviction baseline：累积 attention 作为重要性指标 |
| **CapKV** (2025) | 直接竞品：Gaussian surrogate + leverage scores，O(Nd²+d³) |
| **SnapKV** (2024) | Observation window 投票法 |
| **KIVI** (Liu et al., 2024) | 2-bit KV 量化，可与 eviction 结合 |
| **StreamingLLM** (Xiao et al., 2024) | Attention sink 现象，简单 baseline |
| **EMPIRIC** (ACM 2025) | 实操陷阱：FlashAttention 隐藏 attention scores |

### 经典背景论文

| 论文 | 说明 |
|------|------|
| **Tay et al., "Efficient Transformers: A Survey"**, ACM Computing Surveys 2022 | 理解 Transformer 效率优化的历史脉络 |
| **Zhao et al., "A Survey of Large Language Models"**, arXiv 2023 | LLM 全局视角 |
| **Wan et al., "Efficient LLMs: A Survey"**, TMLR 2024 | 涵盖 KV cache 的高效 LLM 综述 |
| **Zhou et al., "Efficient Inference for LLMs"**, arXiv 2024 | LLM 推理优化的系统性综述 |

### 在线资源

- [Awesome KV Cache Management](https://github.com/TreeAI-Lab/Awesome-KV-Cache-Management) — 最全的 KV Cache 论文列表
- [Awesome KV Cache Optimization](https://github.com/jjiantong/Awesome-KV-Cache-Optimization) — 系统层优化
- [Awesome LLM KV Cache](https://github.com/Zefan-Cai/Awesome-LLM-KV-Cache) — 按年份和方法分类
- [Awesome LLM Compression](https://github.com/HuangOwen/Awesome-LLM-Compression) — 更广的 LLM 压缩领域

---

*文档编写日期：2026-07-03*
*基于：Li et al. (TMLR 2025), Xu & Singh (2026), Jiang et al. (ACL 2026), Hu et al. (CRAD 2026), KV Cache Compression Review (2025)*
