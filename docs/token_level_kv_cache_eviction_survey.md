# Token-Level KV Cache Selection/Eviction 方向综述

> 基于 Li et al. (TMLR 2025)、Xu & Singh (2026)、KV Cache Compression Review (2025)、Hu et al. (CRAD 2026) 对 KV Cache 驱逐/选择方向的系统性总结。

---

## 目录

1. [问题定义与核心挑战](#1-问题定义与核心挑战)
2. [分类体系总览](#2-分类体系总览)
3. [静态 KV Cache 选择](#3-静态-kv-cache-选择static-selection)
4. [动态选择 + 永久驱逐](#4-动态选择--永久驱逐dynamic--permanent-eviction)
5. [动态选择 + 非永久驱逐（层次化存储）](#5-动态选择--非永久驱逐dynamic--non-permanent)
6. [Budget Allocation（预算分配）](#6-budget-allocation预算分配)
7. [方法对比总表](#7-方法对比总表)
8. [与 IB-Evict 的关系](#8-与-ib-evict-的关系)

---

## 1. 问题定义与核心挑战

### 1.1 问题

在自回归生成过程中，LLM 每生成一个新 token 都需要与所有历史 token 做注意力计算。KV Cache 通过缓存已计算的 K/V 向量避免了重复计算，但其内存随序列长度线性增长：

$$\text{KV}_{\text{cache size}} = 2 \times H \times D \times L \times B \times \text{ContextLength}$$

例如 LLaMA-13B 在 128K 上下文中，仅 KV Cache 就需要约 100 GB。

**Token-Level KV Cache Selection/Eviction 的核心思路**：在有限的 cache 预算下，选择性地保留最重要的 token 的 K/V，丢弃不重要的。

### 1.2 核心挑战

根据 Li et al. 和 Xu & Singh 的分析，该方向面临以下关键挑战：

| 挑战 | 描述 |
|------|------|
| **重要性评估** | 用什么指标判断一个 token 的 KV 是否该保留？ |
| **驱逐时机** | Prefill 阶段一次性驱逐 vs Decoding 阶段逐步驱逐？ |
| **永久 vs 临时** | 被驱逐的 KV 是永久丢弃还是暂存到 CPU/SSD？ |
| **粒度选择** | Token-level、Block-level、还是 Cluster-level？ |
| **层间/头间差异** | 不同层、不同注意力头的 KV 重要性分布不同，统一预算是否合理？ |
| **工程约束** | FlashAttention 不暴露完整 attention matrix，如何获取重要性信号？ |

---

## 2. 分类体系总览

### 2.1 Li et al. (TMLR 2025) 的分类

Li et al. 将 KV Cache Selection 按**驱逐时机 + 是否永久驱逐**分为三个子类：

```
                    KV Cache Selection
                           │
       ┌───────────────────┼───────────────────┐
       ▼                   ▼                   ▼
  Static Selection    Dynamic +             Dynamic +
  (静态选择)        Permanent Eviction    Non-Permanent
  Prefill 阶段        (永久驱逐)           (非永久/层次化)
  一次性选择          Decoding 阶段         Decoding 阶段
                     逐步驱逐，永久丢弃    选中的保留在 GPU
                                        未选中的暂存 CPU/SSD
```

此外，Li et al. 将 **Budget Allocation**（预算分配）作为 Token-Level 下的独立子类：

```
Budget Allocation
├── Layer-wise (按层分配): PyramidKV, PyramidInfer, DynamicKV, CAKE, SimLayerKV
└── Head-wise (按头分配): AdaKV, CriticalKV, LeanKV, RazorAttention, HeadKV, DuoAttention
```

### 2.2 Xu & Singh (2026) 的分类

Xu & Singh 将所有 Eviction 方法统一为一个类别，按**重要性评估机制**区分：

| 评估机制 | 代表方法 |
|---------|---------|
| 累积 attention score | H2O |
| Observation window 投票 | SnapKV |
| Proxy-token 打分 | NACL |
| 新颖性度量 | InfiniPot (CaP + NuC) |
| 哈希近似 | HashEvict (LSH + Hamming) |
| 近期注意力模式 | MorphKV (Sum/Max Fusion) |
| 两阶段压缩 | RocketKV (SnapKV + HSA) |
| 自监督重建 | KVzip |
| 自适应预算 | Ada-KV |

### 2.3 Hu et al. (CRAD 2026) 的分类

Hu et al. 将 Token Eviction 作为五类压缩策略之一，并进一步按驱逐粒度区分：

- **Token 级驱逐**：H2O, StreamingLLM
- **Block 级驱逐**：InfLLM, Quest
- **基于聚类的驱逐**：SqueezedAttention, ClusterKV

---

## 3. 静态 KV Cache 选择（Static Selection）

> **特点**：在 Prefill 阶段一次性选出重要 token，生成阶段不再改变。开销最小，但对长输出/多轮对话可能不够灵活。

### 3.1 FastGen (Ge et al., ICLR 2024)

**核心思路**：识别五种基本注意力模式，针对性压缩

- 根据 prompt 的注意力分布类型（local/punctuation/sparse/broad），采用不同的 token 保留策略
- 例如：对 "local attention" 模式保留邻近 token；对 "broad attention" 保留全部 token
- 固定模式分类，不随生成动态调整

**论文**：*Model Tells You What to Discard: Adaptive KV Cache Compression for LLMs*

### 3.2 SnapKV (Li et al., 2024)

**核心思路**：Observation window 投票机制

- 在 prompt 末尾设置一个 "observation window"（如最后 32 个 token）
- 用 window 内 token 的 query 对所有 prefix token 的 key 计算 attention score
- 聚合所有 window 内 query 的 scores，选出 top-K 重要 prefix token
- 使用 1D pooling 聚类周围 token，保留选中 token 及其上下文
- 最终 cache = 选中的 prefix KV + observation window 的 KV

**特点**：
- 只需 Prefill 阶段一次性操作，生成阶段固定不变
- 压缩比可调（取决于 K 值），通常可压缩 8×+
- **局限**：不优化 Prefill 本身；对超长上下文，prefix 太多时仍需大量计算

**论文**：*SnapKV: LLM Knows What You are Looking for Before Generation*

### 3.3 L2Compress (2024)

**核心思路**：Key embedding 的 L2 范数作为重要性指标

- 发现在 decoder-only Transformer 中，Key embedding 的 L2 范数与解码阶段的 attention score 呈负相关
- 低 L2 范数 → 高 attention score → 重要 token
- 保留 L2 范数最低的 top-K token

**论文**：*L2Compress: L2 Norm-Based KV Cache Compression*

### 3.4 Attention-Gate (2024)

**核心思路**：可学习的驱逐策略

- 引入一个参数化的策略网络，对整个上下文序列生成 token-wise 的驱逐决策
- 在上下文中学习哪些 token 该保留、哪些该丢弃
- **不同之处**：这是静态驱逐方法中唯一引入学习的

**论文**：*In-context KV-Cache Eviction for LLMs via Attention-Gate*

---

## 4. 动态选择 + 永久驱逐（Dynamic + Permanent Eviction）

> **特点**：在 Decoding 阶段持续评估并驱逐不重要的 token，被驱逐的 token 永久不可恢复。更灵活适应长生成，但每次驱逐有计算开销。

### 4.1 H2O: Heavy-Hitter Oracle (Zhang et al., NeurIPS 2023) ⭐

**核心思路**：累积 attention score 识别 "Heavy Hitter" token

**算法**：
1. 初始化空 cache
2. 每生成一个新 token：
   - 计算新 token 对所有 cache 中 token 的 attention score
   - 累加每个 cache token 的 attention score（作为 "重要性" 指标）
   - 若 cache 已满，驱逐累积 attention score 最低的 token
3. 始终保留一部分 "recent tokens"（最近 N 个）以确保局部上下文不丢失

**关键 insight**：
- 少量 "Heavy Hitter" token 贡献了大部分 attention mass
- 这些 H2 token 与文本中 token 的**频繁共现**高度相关
- 移除 H2 token 导致显著性能下降

**效果**：
- 保留 20% 的 heavy hitter + 最近 token → 29× 吞吐提升
- 模型：OPT-6.7B, OPT-30B

**IB-Evict 视角**：H2O 是 surrogate 式方法的代表——用累积 attention score 作为 MI 的代理指标。IB-Evict 声称可以直接估计 MI，无需 surrogate。

**论文**：*H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*, NeurIPS 2023

### 4.2 StreamingLLM (Xiao et al., 2024)

**核心思路**：Attention Sink + 滑动窗口

- 发现 attention 计算中存在 **Attention Sink** 现象：序列开头的几个 token 无论语义如何都获得极高 attention score
- 策略：始终保留初始 token（attention sink）+ 最近 token（滑动窗口）
- **极其简单**，无需计算重要性分数
- 超出窗口的 token 被永久驱逐

**局限**：无法回溯窗口外的信息，对需要跨长距离检索的任务（如 Needle-in-a-Haystack）效果差

**论文**：*Efficient Streaming Language Models with Attention Sinks*

### 4.3 LM-Infinite (2024)

**核心思路**：Λ-shaped attention masking + distance ceiling

- 证明传统滑动窗口和相对位置编码无法解决长度泛化问题
- 提出 Λ 形 attention mask：对远处 token 施加逐步衰减的 mask
- 设置 "distance ceiling"：超过某个距离的 token 直接丢弃

**论文**：*LM-Infinite: Simple On-the-Fly Length Generalization for Large Language Models*

### 4.4 BUZZ (2024)

**核心思路**：局部 heavy hitter 选择 + 蜂巢结构

- 类似 H2O，但不是在全局选 heavy hitter，而是在**局部 KV cache 段**内选
- 使用 "beehive-like" 结构，每段独立管理，各选各的 heavy hitter
- 避免 H2O 的全局累积偏差

**论文**：*BUZZ: Beehive-structured KV Cache Management*

### 4.5 NACL (Chen et al., 2024)

**核心思路**：Proxy-token 打分 + 随机驱逐，单次批量操作

**算法**：
1. 选少量 "proxy tokens"（通常是 prompt 末尾的用户问题）
2. 计算所有 token 对 proxy token 的累积 attention score
3. 根据 score 驱逐低分 token
4. **随机驱逐**：将 attention score 转成 softmax 概率分布，按概率采样驱逐，而非简单 top-K
5. **单次批量驱逐**：在 encoding 阶段一次性完成，而非逐步驱逐

**优势**：
- 相比 H2O 的逐 token 驱逐，NACL 只需一次操作，计算开销更低
- 随机驱逐提供多样性，避免系统性偏差

**局限**：Proxy-token 选择是启发式的，可能不适合所有任务

**论文**：*NACL: A General and Effective KV Cache Eviction Framework for LLMs at Inference Time*

### 4.6 Scissorhands (2024)

**核心思路**：持久重要性原则 (Persistence of Importance)

- 观察：token 的重要性在生成过程中具有**持续性**——历史上重要的 token 未来也倾向于重要
- 利用这一特性，只需跟踪历史 attention pattern，即可预测未来重要性
- 保留历史上持续重要的 token

**论文**：*Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression*

### 4.7 Keyformer (Adnan et al., 2024)

**核心思路**：Gumbel logit 调整修正 softmax 偏差

- 发现 KV cache 驱逐会扭曲 softmax 概率分布
- Token 被移除后，剩余 token 的 softmax 权重被重新归一化，导致偏差
- 使用 **Gumbel-softmax 技巧**来修正这种分布扰动
- 在 GPT-J 上实现 2.1× 延迟降低、2.4× 吞吐提升

**论文**：*Keyformer: KV Cache Reduction through Key Tokens Selection for Efficient Generative Inference*

### 4.8 SepLLM (2024)

**核心思路**：分隔符 token 天然重要

- 发现分隔符 token（逗号、句号、换行符等）获得不成比例的高 attention score
- 分隔符天然概括了文本段落的语义
- 策略：保留分隔符 + 初始 token + 重要 token + 最近 token

**论文**：*SepLLM: Accelerate Large Language Models by Compressing One Segment into One Separator*

### 4.9 InfiniPot (2024)

**核心思路**：持续上下文蒸馏 (Continual Context Distillation, CCD)

- 类比 "煮汤锅"——锅快满时，蒸馏掉不必要的内容，保留精华
- 两个重要性指标：
  - **CaP (Catalyst Prompt)**：用一个简短 prompt（如 "Summarize the critical points"）触发模型自我评估哪些 token 重要
  - **NuC (Novelty under Compression)**：衡量 token 相比已有 token 的新颖程度
- 当内存即将饱和时触发蒸馏：保留 top-K + 蒸馏剩余

**特点**：支持 "无限" 长上下文，在固定内存预算内运行

**论文**：*InfiniPot: Infinite Context Processing on Memory-Constrained LLMs*

### 4.10 HashEvict (2024)

**核心思路**：Pre-attention LSH 估计 token 相似度，无需完整 attention 计算

- 使用 **SimHash**（一种局部敏感哈希 LSH）将每个 token 的 key embedding 转为二进制哈希码
- 计算当前 query 的哈希码与各 key 哈希码的 **Hamming distance**
- Hamming distance 最大（最不相似）的 token → 低 attention 相关性 → 驱逐

**优势**：
- 极其轻量：哈希和 Hamming distance 计算都是 GPU 友好的简单操作
- 在 attention 计算**之前**就能完成驱逐，同时节省计算和内存

**局限**：在极低 cache 预算（如 10%）时质量急剧下降

**论文**：*HashEvict: A Pre-Attention KV Cache Eviction Strategy Using Locality-Sensitive Hashing*

### 4.11 MorphKV (2024)

**核心思路**：基于近期 token 的注意力模式动态选择旧 token

- 使用近期 token 的 attention pattern 来判断哪些旧 token 仍然相关
- 两种融合策略：
  - **Sum Fusion**：聚合所有近期 token 的 attention scores（适合保持上下文一致性）
  - **Max Fusion**：取最高单个 attention score（适合需要精准检索的任务）
- 保持恒定 cache 大小

**论文**：*Dialogue without Limits: Constant-Sized KV Caches for Extended Responses in LLMs*

### 4.12 RocketKV (2025)

**核心思路**：两阶段压缩：粗粒度驱逐 + 细粒度动态选择

- **第一阶段**：使用 SnapKV 做粗粒度永久驱逐
- **第二阶段**：使用 **HSA (Hybrid Sparse Attention)** 做细粒度动态选择
  - 将 token 按 page 分组
  - 每 page 存储 max/min key values
  - 基于 page-level 近似快速筛选相关 token
  - 只对选中的 page 做完整 attention

**效果**：最高 400× 压缩，3.7× 加速，几乎无损

**论文**：*RocketKV: Accelerating Long-Context LLM Inference via Two-Stage KV Cache Compression*

### 4.13 KVzip (2025)

**核心思路**：自监督上下文重建，无需 query 信息

- 不依赖具体 query 来评估重要性（"query-agnostic"）
- 通过自监督重建任务：让模型 "重复之前的内容"，观察重建过程中哪些 KV pair 贡献最大
- 对重建贡献大的 token → 重要 → 保留
- 贡献小的 → 驱逐

**优势**：不依赖具体下游 query，可预计算并复用

**论文**：*KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction*

### 4.14 Ada-KV (Yuan et al., 2025)

**核心思路**：按注意力头自适应分配 cache 预算

- 关键观察：不同注意力头有不同注意力分布模式
  - "注意力稀疏头" (attention-sparse)：注意力集中在少数 token 上
  - "注意力分散头" (attention-dispersed)：注意力均匀分布在多个 token 上
- 策略：从稀疏头借用预算分给分散头，最小化整体 eviction loss

**数学基础**：建立了 eviction loss 的理论上界，以此指导预算分配

**特点**：即插即用，可与 SnapKV 等方法叠加

**论文**：*Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference*

---

## 5. 动态选择 + 非永久驱逐（Dynamic + Non-Permanent）

> **特点**：被驱逐的 KV 不永久丢弃，而是暂存到 CPU 内存/SSD，需要时可回取。适合 Needle-in-a-Haystack 等需要回溯的场景，但引入层次化存储管理复杂度。

### 5.1 InfLLM (Xiao et al., 2024)

**核心思路**：Block 级 GPU-CPU 层次化存储

- 将 KV cache 分成固定大小的 block
- 重要 block（初始 token + 当前计算单元）放在 GPU
- 其余 block 放在 CPU
- 需要时从 CPU 回取

**论文**：*InfLLM: Unveiling the Intrinsic Capacity of LLMs for Understanding Extremely Long Sequences with Training-Free Memory*

### 5.2 Quest (Tang et al., 2024, ICML)

**核心思路**：改进的 block 表示，提升 top-K block 检索精度

- 每个 KV cache block 存储 min/max key values 作为近似表示
- 用这些近似值快速估计哪些 block 与当前 query 最相关
- 只加载相关 block 做完整 attention

**论文**：*Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*

### 5.3 PQCache (2024)

**核心思路**：Product Quantization (PQ) + MIPS 检索

- 使用 PQ 码和中心点压缩 KV cache block 的表示
- 通过 Maximum Inner-Product Search (MIPS) 快速定位重要 token
- Block 级管理，非永久驱逐

**论文**：*PQCache: Product Quantization-based KVCache for Long Context LLM Inference*

### 5.4 SqueezedAttention (2024)

**核心思路**：K-Means 聚类 + 语义检索

- 离线阶段：对 key 做 K-Means 聚类，每类用一个中心点（centroid）代表
- 推理时：query 先与各 centroid 比较，快速定位语义相关的 key 簇
- 只加载命中的 key 簇对应的 KV 做完整 attention

**论文**：*SqueezedAttention: Efficient Attention with Hierarchical Cluster-based KV Cache Retrieval*

### 5.5 RetrievalAttention (2024)

**核心思路**：近似最近邻搜索 (ANNS)

- 将 KV cache token 视为向量数据库中的向量
- 使用 ANNS 技术（近似最近邻搜索）快速检索与 query 最相关的 KV
- Token 级粒度

**论文**：*RetrievalAttention: Accelerating Long-Context LLM Inference via Vector Retrieval*

### 5.6 EM-LLM (2024)

**核心思路**：事件分割 + 混合检索

- 将传入 token 动态分割为 "情节事件" (episodic events)
- 混合检索机制：
  - 语义相似度匹配（semantic similarity）
  - 时间上下文（temporal context）
- 事件级粒度

**论文**：*EM-LLM: Human-like Episodic Memory for Infinite Context LLMs*

### 5.7 ClusterKV (2025)

**核心思路**：语义聚类 + 选择性召回

- 将 token 按语义聚类
- 推理时只召回与当前 query 相关的簇
- 同时实现高精度和高效率

**论文**：*ClusterKV: Scalable Semantic Clustering for Long-Context LLM Inference*

### 5.8 SparQ (2024)

**核心思路**：低维检索加速 top-K 选择

- 从 query 向量中选择 r 个最重要的元素（绝对值最大）
- 仅用这些元素对应的维度在 key 矩阵上做近似 attention 计算
- 大幅减少检索维度

**论文**：*SparQ Attention: Bandwidth-Efficient LLM Inference*

### 5.9 InfiniGen (Lee et al., 2024)

**核心思路**：异步预取 + 跨层预测

- 利用相邻层的 query 向量高度相似
- 用当前层的输入和下一层的 Q 权重，提前预估下一层的 Q
- 基于预估 Q 做 KV 预取，与当前层计算重叠

**论文**：*InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management*

### 5.10 RecycledAttention (2024)

**核心思路**：完整保留 KV cache + 周期性 top-K 选择

- 不做任何驱逐，始终保留完整 KV cache
- 但周期性（如每 N 步）做一次 top-K 选择，标记重要 token
- 不省内存，但通过选择性 attention 加速计算

**论文**：*RecycledAttention: Periodic Token Selection for Efficient Decoding*

### 5.11 MagicPIG (2024)

**核心思路**：LSH + CPU 异构计算

- 发现 attention-based top-K 选择可能导致性能下降
- 使用 **Locality Sensitive Hashing (LSH)** 替代 attention score 做 token 检索
- LSH 哈希表存储在 CPU 上，在 CPU 上做注意力估计
- GPU-CPU 异构计算框架

**论文**：*MagicPIG: LSH Sampling for Efficient LLM Generation*

### 5.12 Loki (2024)

**核心思路**：PCA 降维 + 动态 top-K

- 观察：attention key 向量位于低维空间
- 用 PCA 降维后做快速检索，显著减少计算和内存开销
- 动态 top-K token 选择

**论文**：*Loki: Low-Rank Key Cache for Efficient Attention*

### 5.13 LoopServe (2025)

**核心思路**：自适应两阶段加速

- 阶段一：在线注意力稀疏化 (online attention sparsification)
- 阶段二：渐进式 KV 压缩 (progressive KV compression)
- 两阶段协同，同时优化质量和速度

**论文**：*LoopServe: Loosely-Coupled and Progressive LLM Acceleration System*

---

## 6. Budget Allocation（预算分配）

> Li et al. 将其独立于 Selection 之外，但本质也服务于"选择哪些 token 保留"——区别在于它决定的是**每层/每头保留多少**，而非具体保留哪些。

### 6.1 Layer-wise Budget Allocation（按层分配）

| 方法 | 核心思路 |
|------|---------|
| **PyramidKV** | 金字塔形分配：浅层保留更多 KV，深层保留更少。因为浅层注意力均匀分布，深层注意力集中 |
| **PyramidInfer** | 类似金字塔，但在解码阶段动态更新重要 token 集 |
| **DynamicKV** | 输入自适应：分析各层的注意力模式，动态分配预算 |
| **PrefixKV** | 根据每层的平均 attention score 自适应确定保留数量 |
| **CAKE** | 结合空间和时间两个维度的注意力分析，计算每层的偏好分数 |
| **SimLayerKV** | 识别 "lazy layers"（无法捕捉长距离依赖的层），这些层只保留初始 + 最近 token |

### 6.2 Head-wise Budget Allocation（按头分配）

| 方法 | 核心思路 |
|------|---------|
| **AdaKV** | 头部自适应：从 "注意力稀疏头" 借预算给 "注意力分散头"，最小化 L1 损失上界 |
| **CriticalKV** | 在 AdaKV 基础上引入 value state 和参数矩阵的考量，最小化最大输出扰动 |
| **LeanKV** | 最大化注意力保留率的头自适应预算 |
| **RazorAttention** | 识别 "回声头" (echo heads) 和 "归纳头" (induction heads)，针对性分配；引入补偿 token |
| **HeadKV** | 区分 "检索头" (retrieval heads) 和 "推理头" (reasoning heads) 分配不同预算 |
| **DuoAttention** | 可学习的检索头识别 + 自适应预算 |

---

## 7. 方法对比总表

### 7.1 核心 Eviction 方法对比

| 方法 | 年份 | 重要性指标 | 驱逐时机 | 永久驱逐 | 粒度 | 训练需求 | 特点 |
|------|------|-----------|---------|---------|------|---------|------|
| **FastGen** | 2024 | 五种 attention 模式 | Prefill 一次性 | ✓ | Token | 否 | 模式感知，分类压缩 |
| **SnapKV** | 2024 | Observation window 投票 | Prefill 一次性 | ✓ | Token | 否 | 最常用的 prefill 压缩 |
| **L2Compress** | 2024 | Key 的 L2 范数 | Prefill 一次性 | — | Token | 否 | 极简，无推理开销 |
| **Attention-Gate** | 2024 | 可学习策略网络 | Prefill 一次性 | ✓ | Token | 需训练 | 唯一引入学习的静态方法 |
| **StreamingLLM** | 2024 | 位置（初始+最近）| Decoding 逐步 | ✓ | Token | 否 | Attention sink 发现 |
| **H2O** ⭐ | 2023 | 累积 attention score | Decoding 逐步 | ✓ | Token | 否 | Eviction 方向奠基作 |
| **BUZZ** | 2024 | 局部 heavy hitter | Decoding 逐步 | ✓ | Token | 否 | 局部 vs 全局的选择 |
| **NACL** | 2024 | Proxy-token 打分 | Prefill 单次批量 | ✓ | Token | 否 | 单次批量 + 随机 |
| **Scissorhands** | 2024 | 历史重要性持续性 | Decoding 逐步 | ✓ | Token | 否 | 利用时间持续性 |
| **Keyformer** | 2024 | 累积 attn + Gumbel | Decoding 逐步 | ✓ | Token | 否 | 修正 softmax 偏差 |
| **SepLLM** | 2024 | 分隔符 token | Decoding | ✓ | Token | 否 | 利用标点符号 |
| **InfiniPot** | 2024 | CaP + NuC (新颖性) | Prefill 蒸馏 | ✓ | Token | 否 | "无限" 上下文 |
| **HashEvict** | 2024 | LSH + Hamming | Decoding/Pre-attn | ✓ | Token | 否 | 无需 attention 计算 |
| **MorphKV** | 2024 | Sum/Max Fusion | Decoding 逐步 | ✓ | Token | 否 | 基于近期 pattern |
| **RocketKV** | 2025 | SnapKV + HSA | 两阶段 | ✓ | Page | 否 | 400× 压缩 |
| **KVzip** | 2025 | 自监督重建 | Prefill | ✓ | Token | 否 | Query-agnostic |
| **Ada-KV** | 2025 | 头自适应预算 | Prefill 后 | ✓ | Token | 否 | 头级差异化 |

### 7.2 非永久驱逐 / 层次化方法

| 方法 | 年份 | 检索方式 | 存储层级 | 粒度 |
|------|------|---------|---------|------|
| **InfLLM** | 2024 | Block 级 GPU-CPU 管理 | GPU + CPU | Block |
| **Quest** | 2024 | Min/max key 近似检索 | GPU + CPU | Block |
| **PQCache** | 2024 | Product Quantization + MIPS | GPU + CPU | Block |
| **SqueezedAttention** | 2024 | K-Means 聚类 + centroid | GPU + CPU | Cluster |
| **RetrievalAttention** | 2024 | 近似最近邻 (ANNS) | GPU + CPU | Token |
| **EM-LLM** | 2024 | 事件分割 + 混合检索 | GPU + CPU | Event |
| **ClusterKV** | 2025 | 语义聚类召回 | GPU + CPU | Cluster |
| **SparQ** | 2024 | 低维近似 attention | GPU | Token |
| **InfiniGen** | 2024 | 跨层异步预取 | GPU + CPU | Token |
| **MagicPIG** | 2024 | LSH + CPU 异构计算 | GPU + CPU | Token |
| **Loki** | 2024 | PCA 降维 + 动态 top-K | GPU | Token |
| **LoopServe** | 2025 | 两阶段渐进压缩 | GPU + CPU | Token |

---

## 8. 与 IB-Evict 的关系

### 8.1 IB-Evict 在分类中的位置

```
IB-Evict = Token-Level × Dynamic Selection with Permanent Eviction
         = Token-Level × Cache Eviction (Xu & Singh 分类)
         = Token Eviction-based (Hu et al. 分类)
```

### 8.2 核心竞争维度

IB-Evict 的核心创新在于**重要性评估指标**。当前所有方法的对比如下：

| 方法 | 重要性指标 | 与 IB-Evict 的关系 |
|------|-----------|-------------------|
| **H2O** | 累积 attention score | 🔴 核心 baseline：surrogate 式方法代表 |
| **SnapKV** | Observation window 投票 | 🟡 Prefill 阶段压缩，不同场景 |
| **NACL** | Proxy-token 打分 | 🟡 单次批量驱逐 |
| **HashEvict** | LSH + Hamming distance | 🟢 轻量级替代 |
| **RocketKV** | SnapKV + HSA | 🟡 两阶段，粗+细 |
| **KVzip** | 自监督重建 | 🟢 Query-agnostic，互补 |
| **Ada-KV** | 头自适应预算 | 🟢 可与 IB-Evict 叠加的预算分配 |
| ***IB-Evict*** | ***直接 IB 估计，无 surrogate*** | ⭐ **差异化**：理论上更精确 |

### 8.3 可叠加的方向

IB-Evict 可与以下方法叠加使用：

1. **+ Ada-KV**：IB-Evict 选 token → Ada-KV 决定每头保留多少
2. **+ 量化（KIVI）**：IB-Evict 驱逐不重要 token → 剩余 token 量化到 2-bit
3. **+ 层次化存储（InfLLM）**：IB-Evict 选 GPU 保留集 → 其他暂存 CPU
4. **+ 两阶段（RocketKV）**：IB-Evict 替代 HSA 做细粒度选择

---

## 参考文献

- Li et al., *A Survey on Large Language Model Acceleration based on KV Cache Management*, TMLR 2025
- Xu & Singh, *KV Cache Optimization Strategies for Scalable and Efficient LLM Inference*, arXiv 2603.20397, 2026
- *KV Cache Compression for Inference Efficiency in LLMs: A Review*, arXiv 2508.06297, 2025
- Hu et al., *面向大语言模型推理的KV缓存压缩方法综述*, 计算机研究与发展, 2026
- Jiang et al., *Towards Efficient LLM Serving: A Survey on System-Aware KV Cache Optimization*, ACL 2026 Findings

---

*文档编写日期：2026-07-03*
