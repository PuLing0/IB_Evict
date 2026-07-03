# IB-Evict: Beyond Linear Surrogates — Direct Information Bottleneck Estimation for Dynamic KV Cache Eviction

> **项目目录**：`/Users/sijuzheng/research/2026-Q1/project/IB_Evict/`
>
> **状态**：方法与竞争分析文档
>
> **目标会议**：ICLR 2027 / ICML 2027
>
> **核心竞争论文**：CapKV (arXiv 2604.25975, 2026.04)

---

## 目录

1. [背景：KV Cache 驱逐问题](#1-背景kv-cache-驱逐问题)
2. [信息瓶颈视角](#2-信息瓶颈视角)
3. [CapKV 完整解读](#3-capkv-完整解读)
   - [3.1 线性高斯代理模型](#31-线性高斯代理模型)
   - [3.2 封闭形式推导：log-det 目标](#32-封闭形式推导log-det-目标)
   - [3.3 从全局最优到贪心近似：Matrix Determinant Lemma](#33-从全局最优到贪心近似matrix-determinant-lemma)
   - [3.4 Leverage Score 的物理意义](#34-leverage-score-的物理意义)
   - [3.5 Query 权重的增量计算](#35-query-权重的增量计算)
   - [3.6 完整 Pipeline](#36-完整-pipeline)
   - [3.7 CapKV 的局限](#37-capkv-的局限)
4. [IB-Evict：我们的方案](#4-ib-evict我们的方案)
   - [4.1 核心洞察：Attention Score 就是互信息代理](#41-核心洞察attention-score-就是互信息代理)
   - [4.2 多视角 IB Score](#42-多视角-ib-score)
   - [4.3 时间平滑 IB Score](#43-时间平滑-ib-score)
   - [4.4 K/V 不对称建模](#44-kv-不对称建模)
   - [4.5 IB 驱动的 RL 策略优化](#45-ib-驱动的-rl-策略优化)
   - [4.6 完整 Pipeline](#46-完整-pipeline)
5. [CapKV vs. IB-Evict 对照表](#5-capkv-vs-ib-evict-对照表)
6. [创新点列表（论文用）](#6-创新点列表论文用)
7. [实验计划](#7-实验计划)
8. [时间线](#8-时间线)

---

## 1. 背景：KV Cache 驱逐问题

### 1.1 什么是 KV Cache？

Transformer 模型在自回归生成时，为了避免每次生成新 token 时重新计算所有历史 token 的 attention，会把已经算好的 Key (K) 和 Value (V) 向量存储起来。这就是 KV Cache。

- **Key (K)**：编码了 token "是什么"的标识信息
- **Value (V)**：编码了 token "携带什么语义内容"
- KV Cache 大小随上下文长度（token 数量）线性增长

### 1.2 驱逐问题的定义

在长上下文推理（如 128K tokens）中，KV Cache 可能会超出 GPU 显存限制。此时必须**驱逐**一部分 token，只保留最重要的 K 个。

**核心问题**：给定 N 个 token 的 KV Cache，只能保留 K 个（K < N），应该保留哪些，使得对模型生成质量的影响最小？

### 1.3 相关方法分类

| 类别 | 核心理念 | 代表工作 |
|------|---------|---------|
| Attention-based | 用注意力分数作为重要性的代理 | H2O (NeurIPS 2023), SnapKV (2024) |
| Structure-aware | 基于 KV 向量的几何结构 | KeyDiff, Knorm (2024) |
| Query-aware | 结合查询相关性 | ContrastKV (ACL 2026), IntentKV (ACL 2026) |
| Time-aware | 考虑重要性随时间动态变化 | LazyEviction (ACL 2026) |
| **IB-based** | 用信息瓶颈理论统一评分 | **CapKV (2026)** → **IB-Evict（本工作）** |

---

## 2. 信息瓶颈视角

### 2.1 经典 IB 公式

信息瓶颈（Information Bottleneck, IB）由 Tishby (1999) 提出，核心优化目标是：

$$\min_{p(\hat{X}|X)} \; I(X; \hat{X}) - \beta \cdot I(\hat{X}; Y)$$

- $I(X; \hat{X})$：压缩后的表示 $\hat{X}$ 保留了原始输入 $X$ 多少信息（压缩率）
- $I(\hat{X}; Y)$：压缩后的表示 $\hat{X}$ 对预测目标 $Y$ 的贡献（保真度）
- $\beta$：平衡参数

**直觉**：用最少的存储空间，保留最多「对任务有用的」信息。

### 2.2 IB 类比到 KV Cache 驱逐

- $X$ = 完整 KV Cache（所有 token）
- $\hat{X}$ = 保留的 KV Cache 子集（驱逐后的）
- $Y$ = 模型需要生成的输出

**目标**：找到一个 KV 子集，使得 $I(\hat{K}; Y)$ 最大化（压缩后的缓存仍能很好地预测输出），同时 $|C| \leq B$（满足缓存预算）。

---

## 3. CapKV 完整解读

> CapKV: "Rethinking KV Cache Eviction via a Unified Information-Theoretic Objective" (arXiv 2604.25975, 2026.04)

CapKV 的核心贡献是**首次将 IB 框架引入 KV Cache 驱逐**，并证明各类现有的启发式驱逐方法（H2O、SnapKV、Knorm、KeyDiff 等）都可以被理解为同一个信息容量最大化目标的不同近似。但其技术路线与我们有本质区别。

### 3.1 线性高斯代理模型

**问题**：真实的 $I(q; Y \mid Z_C)$ 在 Transformer 中无法直接计算——softmax 非线性、多层叠加等因素使得互信息没有封闭形式。

**CapKV 的解法**：引入一个**线性高斯代理模型**来近似真实 attention：

$$Y = \underbrace{U_C K_C}_{A} \cdot q + \varepsilon, \qquad q \sim \mathcal{N}(\mu_Q, \Lambda_Q), \qquad \varepsilon \sim \mathcal{N}(0, \Sigma_{\text{noise}})$$

其中：
- $K_C$：保留 token 的 Key 向量堆叠
- $U_C$：保留 token 的 Value 输出方向
- $q$：未来查询，假设服从**高斯分布**
- $Y$：attention 输出
- $\varepsilon$：噪声项，用来吸收被丢弃的 softmax 非线性

**这个假设的问题**（CapKV 作者自认）：
1. 丢弃了 softmax 的非线性竞争机制
2. 将 query 分布建模为高斯，而真实 query 是当前 token 语义决定的——化学 query 和历史 query 在空间中方向截然不同
3. 将 attention 简化为线性变换 $Y = Aq + \varepsilon$

### 3.2 封闭形式推导：log-det 目标

在线性高斯信道中，互信息有经典的封闭形式。对于信道 $Y = A q + \varepsilon$：

$$I(q; Y \mid Z_C) = \frac{1}{2} \log \det\!\left(I + \Sigma_{\text{noise}}^{-1} U_C K_C \Lambda_Q K_C^\top U_C^\top\right)$$

简化（假设各单位矩阵）：

$$I(q; Y \mid Z_C) \propto \log \det\!\left(I + \sum_{i \in C} w_i v_i v_i^\top\right)$$

**$\log\det$ 的几何意义**：行列式度量的是保留的值向量集合在 $d$ 维 embedding 空间中所张成的**超体积**。体积越大 → 向量之间越不冗余 → 覆盖的方向越多 → 信息越丰富。

**类比**（$d=2$）：
- 两个共线向量 $[3,0]$ 和 $[2.5,0]$ → 张成的面积 $\approx 0$ → 冗余
- 两个正交向量 $[3,0]$ 和 $[0,3]$ → 张成的面积 $=9$ → 信息丰富

### 3.3 从全局最优到贪心近似：Matrix Determinant Lemma

**原始问题**：$\max_{C,|C|=K} \log\det(I + \sum_{i \in C} w_i v_i v_i^\top)$ 是组合优化，$\binom{N}{K}$ 不可枚举。

**贪心近似**：每次选「边际贡献最大」的 token。

利用 **Matrix Determinant Lemma**：

$$\log\det(A + w v v^\top) - \log\det(A) = \log(1 + w \cdot v^\top A^{-1} v) \approx w \cdot v^\top A^{-1} v$$

这就是 **Leverage Score**（杠杆分数）的理论来源——它是每个 token 对信息矩阵行列式边际贡献的一阶近似。

### 3.4 Leverage Score 的物理意义

$$s_i = \underbrace{w_i}_{\text{query 相关性}} \times \underbrace{v_i^\top A^{-1} v_i}_{\text{几何稀缺度}}$$

**两部分各自的含义**：

| 分量 | 物理含义 | 计算 |
|------|---------|------|
| $w_i$ | "这个 token 与查询有多相关？" | $\exp(k_i \cdot \mu_q \cdot \tau)$ |
| $v_i^\top A^{-1} v_i$ | "这个 token 的方向有多稀缺？" | 在 $A^{-1}$ 度量下的马氏距离平方 |

**$A$ 和 $A^{-1}$ 的角色**：

- $A = I + \sum_i w_i v_i v_i^\top$（$d \times d$ 矩阵，$d$ 是 head_dim，例如 128）
- $A$ 是一张「信息覆盖地图」：对角线记录每个方向已堆积多少信息，非对角线记录方向间的耦合
- $A^{-1}$ 是「稀缺度度量器」：**已有 token 密集的方向 → $A^{-1}$ 该分量小（惩罚冗余）；空旷的方向 → $A^{-1}$ 该分量大（奖励多样性）**
- $v_i^\top A^{-1} v_i$ = 在这个稀缺度地图上测量 $v_i$ 指向了多空旷的方向

**为什么需要 $A^{-1}$？** 因为直接比较两两向量的余弦相似度无法捕捉多个向量的联合冗余效应——10 个 token 同时在 x 方向附近，它们中的任何一个都可能与某个邻居夹角 30°，但它们联合已让 x 方向完全饱和。只有 $A^{-1}$（作为精度矩阵/协方差逆矩阵）能统一度量「已有集合作为整体占据了多少空间」。

### 3.5 Query 权重的增量计算

$\mu_q$ 是过去所有 query 向量的平均值。但它**不需要缓存所有 Q**，可以用在线均值更新公式增量维护：

```python
# 初始化
mu_q = zeros(d)      # d 维零向量
count = 0

# 每次产生新 query q_new 时：
count += 1
mu_q += (q_new - mu_q) / count    # O(d)，仅需一个 d 维向量
```

这保证空间开销是 $O(d)$ 而非 $O(Nd)$。

### 3.6 完整 Pipeline

```
输入: N 个 token 的 Key (k_i) 和 Value (v_i) 向量
      缓存预算: K 个 token
      过去 query 的均值 μ_q（增量维护）

Step 1 — 计算 query 权重:
    对每个 token i:
        w_i = exp(k_i · μ_q · τ)

Step 2 — 构建信息矩阵 A (d×d):
    A = I_{d×d}
    对每个 token i:
        A += w_i · (v_i v_i^T)

Step 3 — 求 A 的逆矩阵 (d×d):
    A_inv = inverse(A)              # O(d³)

Step 4 — 计算 leverage score:
    对每个 token i:
        s_i = w_i · (v_i^T · A_inv · v_i)

Step 5 — 驱逐:
    保留 s_i 最大的 K 个 token
    丢弃其余

复杂度: O(Nd² + d³)
```

### 3.7 CapKV 的局限

1. **线性高斯代理模型丢弃 softmax 非线性**：softmax 是 attention 区分"相关"与"不相关"的核心机制，线性近似会低估"与特定 query 极度相关"的 token 的重要性
2. **高斯 query 假设忽略了 query 的离散选择结构**：真实 query 是当前 token 语义决定的，"化学 query"和"历史 query"在空间中方向可能完全不同，用单一高斯分布建模抹杀了这种差异
3. **静态评分，无时间动态**：一次性评分后不再更新，无法捕获 LazyEviction 发现的 Token Importance Recurrence
4. **仅依赖 value 向量的几何结构**：leverage score 主要基于 value，key 仅用于 query 权重计算中的点积——忽略了 key 携带的位置编码信息
5. **不区分 K 和 V**：FusedKV (ICLR 2026) 已证明 K 和 V 的信息分布在层间有本质差异，但 CapKV 对二者用同一套评分
6. **计算复杂度**：$O(Nd² + d³)$ 在长上下文场景下不可忽略（$A$ 的构建和求逆）

*CapKV 作者自认的局限（原文直引）*：
> "The proposed capacity-based framework relies on a linear-Gaussian surrogate, which may not fully capture the nonlinear dynamics in Transformers. Exploring richer surrogate models that incorporate controlled nonlinearity remains an important direction for future work."

---

## 4. IB-Evict：我们的方案

### 4.1 核心洞察：Attention Score 就是互信息代理

**CapKV 的做法**：

$$\text{真实 attention} \xrightarrow{\text{线性高斯近似}} \text{closed-form log-det} \xrightarrow{\text{greedy 近似}} \text{leverage score}$$

**IB-Evict 的做法**：

$$\text{真实 attention score} \xrightarrow{\text{直接解读}} \text{IB score}$$

**为什么 attention score 天然是 $I(K; Y)$ 的代理？**

Transformer 的 attention 机制设计初衷就是让模型学会"关注与当前预测相关的信息"。形式化地：

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V$$

其中 $\text{softmax}(QK^\top/\sqrt{d})$ 的每个元素 $a_{ij}$ 度量了 query token $i$ 与 key token $j$ 的语义对齐程度。在训练好的模型中，$a_{ij}$ 越大的 token 就是"对该 query 信息量越大的 token"。

因此，token $t$ 的 IB score 可以直接定义为：

$$s_t = \mathbb{E}_{q \sim \text{calibration}}\left[\text{Attention}(q, k_t)\right]$$

**不需要代理模型，不假设线性高斯，不丢弃 softmax——直接用模型自己计算的 attention score 作为互信息代理。** 这是一个零额外计算开销的 IB score 估计器。

### 4.2 多视角 IB Score

ContrastKV (ACL 2026) 发现纯 attention 信号在高驱逐率下不可靠，需要语义和结构信号互补。我们将其统一在 IB 框架内：

$$s_i = \alpha \cdot \underbrace{\mathbb{E}[\text{Attention}]}_{\text{语义 IB}} + (1-\alpha) \cdot \underbrace{f(\text{PositionPattern})}_{\text{结构 IB}}$$

- **语义 IB**：query 依赖的 attention score 聚合（与 CapKV 的 $w_i$ 对应，但无需代理模型）
- **结构 IB**：编码 token 的位置信息稳定性（是否在多个上下文中都被一致地关注），捕获位置编码 (RoPE) 在语义之外贡献的信息

### 4.3 时间平滑 IB Score

LazyEviction (ACL 2026) 发现了 **Token Importance Recurrence** 现象：token 的重要性不是单调的——在解码第 10 步被判定为"不重要"的 token，到第 50 步可能重新变得关键。

我们用指数移动平均 (EMA) 平滑 IB score：

$$s_t^{(n)} = \gamma \cdot s_t^{(n-1)} + (1-\gamma) \cdot s_t^{(\text{instant})}$$

- $\gamma$ 控制平滑程度
- 即使当前步的 attention 很低，如果历史上多次获得高 attention，平滑后的 IB score 仍会保留一部分缓存
- **从信息论角度解释了 LazyEviction 的 observation window 机制**

### 4.4 K/V 不对称建模

FusedKV (ICLR 2026) 发现：
- Value cache 的信息主要从底层继承
- Key cache 的信息从底层和中层融合
- K 和 V 在层间的信息分布有本质差异

我们对 Key 和 Value 分别计算 IB score：
- 在浅层，对 Value 分配更多缓存预算（因为 Value 的底层信息贡献大）
- 在中间层，对 Key 分配更多（因为 Key 在中间层贡献更大）

### 4.5 IB 驱动的 RL 策略优化

Apple 的 KVP (ICML 2026) 证明 RL 训练的驱逐策略可以超越任何静态评分规则，但其 reward 是纯效用驱动的。

我们的做法：
1. 用 IB score 作为 RL policy 的**先验初始化**——agent 从一个已在信息论意义上足够好的起点开始
2. 用 RL 对驱逐策略进行在线微调
3. Reward 函数融合 IB 理论指导（在 IB score 接近时更信任 IB，差异大时允许 RL 调整）

这连接了 CapKV（理论驱动）和 KVP（RL 驱动）两条线。

### 4.6 完整 Pipeline

```
输入: N 个 token 的 attention scores (推理中已计算)
      缓存预算: K

Step 1 — 计算多视角 IB score (O(N)):
    对每个 token i:
        s_sem[i] = mean(Attention(:, i))         # 语义 IB：聚合所有 query 的 attention
        s_str[i] = PositionStability(i)          # 结构 IB：位置信息稳定性
        s_instant[i] = α·s_sem[i] + (1-α)·s_str[i]

Step 2 — 时间平滑 (O(N)):
    s[i] = γ · s_prev[i] + (1-γ) · s_instant[i]

Step 3 — K/V 不对称调整 (层相关):
    对浅层: 在 Value 上放大 s[i]
    对中层: 在 Key 上放大 s[i]

Step 4 — 驱逐:
    保留 s[i] 最大的 K 个 token

Step 5 (可选) — RL 微调:
    用 IB score 初始化 policy
    在线 RL 微调驱逐决策

复杂度: O(N) — 零额外矩阵构建，无需求逆
```

---

## 5. CapKV vs. IB-Evict 对照表

| 维度 | CapKV | IB-Evict（本工作） |
|------|-------|-------------------|
| **互信息估计方式** | 线性高斯代理 → log-det 封闭解 | 无需代理：attention score 本身就是 MI 代理 |
| **是否需要代理假设** | ✅ $Y = UKq + \varepsilon$, $q \sim \mathcal{N}$ | ❌ 无任何分布假设 |
| **softmax 非线性** | 丢弃 | 保留（attention score 内化了 softmax） |
| **评分信号** | 单视角：leverage score（value + query 权重） | 多视角：语义 IB + 结构 IB + 时间 IB |
| **时间建模** | ❌ 无。一次评分，静态决策 | ✅ EMA 平滑建模 Token Importance Recurrence |
| **K/V 区分** | ❌ 使用相同的评分机制 | ✅ 按层分别建模（基于 FusedKV 的发现） |
| **RL 优化** | ❌ 纯推理时方法 | ✅ IB score 作为 RL policy 先验 |
| **计算复杂度** | $O(N d^2 + d^3)$ | $O(N)$ |
| **解码阶段更新** | 每次驱逐时重新计算 leverage score | EMA 增量更新 |
| **核心贡献** | 证明 IB 统一了各类启发式驱逐方法 | 证明不需要代理模型就能做 IB 驱逐，且做得更好、更快、更动态 |

---

## 6. 创新点列表（论文用）

1. **无需代理模型的直接 IB 估计**
   证明 Transformer 的 attention score 是 $I(K; Y)$ 的无偏统计代理，无需 CapKV 的线性高斯假设——消除了 CapKV 自认的主要局限，是"从代理到直接"的质的飞跃

2. **动态 IB Score 与时间平滑**
   首次将 token 重要性的时序动态纳入 IB 框架，用 EMA 平滑从信息论角度解释并解决了 LazyEviction 发现的 Token Importance Recurrence

3. **多视角 IB + K/V 不对称建模**
   统一语义和结构信号在 IB 框架内最优融合；首次发现 Key 和 Value 的信息贡献在层间不对称，并分别建模

4. **IB 驱动的 RL 策略优化**
   将 IB score 作为驱逐策略的先验分布，用 RL 做在线微调——连接了 CapKV（理论驱动）和 KVP（RL 驱动）两条线

5. **O(N) 高效实现**
   相比 CapKV 的 $O(N d^2 + d^3)$，无需构建 capacity matrix 和求逆，从已有 attention score 直接聚合，计算开销降低了一个数量级

---

## 7. 实验计划

### 7.1 Baseline

- **必选**：CapKV（直接对比）、SnapKV、H2O、Knorm、KeyDiff、Expected Attention
- **可选**：KVP (Apple RL)、ContrastKV

### 7.2 模型

- Qwen3-8B / 14B（对齐 CapKV 的实验设置）
- LLaMA-3.1-8B
- 可选：Mistral-7B, DeepSeek-V2

### 7.3 Benchmark

- **LongBench**（16 任务，CapKV 的主评测集）
- **Needle-in-a-Haystack**（长上下文检索）
- **AIME25**（长推理链下的动态驱逐，CapKV 的 Fig.4）
- **RULER**（多任务长上下文）

### 7.4 消融实验

- 去掉时间平滑 → 观察在 dynamic eviction 下的退化
- 去掉多信号融合 → 验证结构 IB 的贡献
- 去掉 K/V 不对称 → 验证不对称建模的贡献
- EMA $\gamma$ 参数 sweep → 验证鲁棒性

### 7.5 效率分析

- Wall-clock 对比（CapKV 的 $O(Nd²+d³)$ vs. 我们的 $O(N)$）
- 在 128K 上下文下测量实际延迟

---

## 8. 时间线

| 时间段 | 任务 | 里程碑 |
|--------|------|--------|
| **7/3–7/7** | 复现 CapKV (Qwen3-8B + LongBench) | CapKV baseline 跑通 |
| **7/8–7/21** | 实现 IB-Evict 核心 pipeline | attention scoring + EMA + 多信号 fusion |
| **7/22–8/4** | 核心实验：LongBench 全量 + 消融 + 效率 | 主要结果表格完成 |
| **8/5–8/18** | 解码阶段动态驱逐 + AIME25 | 动态驱逐对比实验完成 |
| **8/19–9/1** | 论文初稿 | Introduction + Method + 80% Experiments |
| **9/2–9/18** | 打磨 + 内部 review + 补充实验 | 提交 ready |
| **9/19** | ICLR 2027 Abstract 截止 |  |
| **9/24** | ICLR 2027 Paper 截止 |  |
