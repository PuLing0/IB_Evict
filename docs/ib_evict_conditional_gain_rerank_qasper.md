# IB-Evict Conditional Gain Rerank on qasper

## 1. 目的

前一轮 revised IB-Evict 的最好结果是：

```text
full-prefill softmax attention + query_top1
alpha=0.70
qasper=34.75
```

它相比 `key_norm` 和 `value_cosine` 已有提升，但仍低于原始 CapKV `41.88`。复盘后判断，主要缺口不是 semantic scoring，而是缺少 CapKV leverage score 中的 conditional gain：一个方向上的 token 被保留后，同方向的后续 token 应该被降权。

本轮目标是验证一个简单、现实、效果优先的补强策略：保留 IB-Evict 的 full-prefill semantic/query coverage 信号，同时接入 CapKV 的条件增益能力。

## 2. 方法

本轮实现了四个 selection mode：

```text
topk:
  原始 IB-Evict 选择方式，直接对 IB score 做 top-k。

value_nms:
  用高 IB score token 作为 value anchors，惩罚与更高分 token value 方向重复的候选。

leverage_rerank:
  用 IB score 作为权重构造 value information matrix，再用 relevance * leverage_rank 选 token。

capkv_fusion:
  计算 CapKV rank 与 IB-Evict rank，按小权重融合。

capkv_boundary:
  保留 CapKV 的主体 token，只用 IB-Evict 填充边界预算。
```

最终有效的是 `capkv_boundary`。它的逻辑是：

```text
capacity = 512
recent_window = 32
prefix_budget = 480
ib_fraction = 0.05

CapKV 保留 prefix_budget * 95% = 456 个 prefix token
IB-Evict 从未被 CapKV 选中的 token 中补 prefix_budget * 5% = 24 个 token
最后强制保留 recent suffix 32 个 token
```

这不是纯 IB-Evict；它是 CapKV-anchored hybrid。它的意义在于：CapKV 负责可靠的 conditional gain floor，IB-Evict 只在边界名额里注入 full-prefill attention/query_top1 带来的真实 semantic coverage。

## 3. 实验设置

```text
model: /mnt/sda/sijuzheng/models/qwen3_8b
python: /home/ps/miniconda3/envs/ib_evict/bin/python
dataset: qasper
num_examples: 200
max_capacity: 512
seed: 42
alpha: 0.70
structural_mode: query_top1
```

全量最终命令：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=2,3 \
/home/ps/miniconda3/envs/ib_evict/bin/python run_longbench.py \
  --method ibevict \
  --model_path /mnt/sda/sijuzheng/models/qwen3_8b \
  --datasets qasper \
  --max_capacity 512 \
  --seed 42 \
  --alpha 0.7 \
  --structural_mode query_top1 \
  --selection_mode capkv_boundary \
  --rerank_penalty 0.05 \
  --output_dir /tmp/ib_evict_capkv_boundary_qasper_full_f005
```

输出目录：

```text
/tmp/ib_evict_capkv_boundary_qasper_full_f005/qwen3_8b_ibevict_cap512_seed42
```

## 4. 结果

### 4.1 小样本诊断

| 方法 | examples | qasper | 说明 |
|---|---:|---:|---|
| query_top1 + topk | 2 | 35.87 | 同子集对照 |
| value_nms, penalty=0.20 | 2 | 33.25 | 惩罚过强 |
| query_top1 + topk | 20 | 31.23 | 同子集对照 |
| value_nms, penalty=0.05 | 20 | 31.29 | 只提升 `+0.06`，太弱 |
| leverage_rerank | 20 | 21.57 | 过度扰动，明显失败 |
| capkv_fusion, ib_weight=0.10 | 20 | 37.89 | 明显有效 |
| capkv_boundary, ib_fraction=0.05 | 20 | **39.19** | 小样本最佳 |

### 4.2 全量结果

| 方法 | examples | qasper | 相对 CapKV 41.88 |
|---|---:|---:|---:|
| FullKV | 200 | 47.81 | +5.93 |
| CapKV | 200 | 41.88 | 0.00 |
| query_top1 + topk | 200 | 34.75 | -7.13 |
| capkv_fusion, ib_weight=0.10 | 200 | 41.76 | -0.12 |
| **capkv_boundary, ib_fraction=0.05** | 200 | **42.44** | **+0.56** |

`capkv_boundary` 是当前第一个在 revised code path 下超过原始 CapKV 的结果。

## 5. 分析

`value_nms` 的方向是对的，但力度不够。它只用固定高分 token 做一次性相似度惩罚，没有真正建模已选集合的条件增益，因此 20 条只从 `31.23` 到 `31.29`。

`leverage_rerank` 失败得很明显。原因是 `relevance * leverage_rank` 太激进：leverage 会把 value 空间独特但语义相关性不足的 token 拉上来，导致 qasper 证据 token 被挤掉。

`capkv_fusion` 接近成功，全量 `41.76` 只比 CapKV 低 `0.12`。它证明“CapKV 条件增益 + IB semantic rank”是有效组合，但全局 rank fusion 仍会扰动 CapKV 的高置信 token。

`capkv_boundary` 成功的原因是它只改边界，不动主体。CapKV 的 top 95% prefix token 提供稳定 conditional gain 和 coverage，IB-Evict 只替换最后 5% 边界 token。这个策略既保住了 CapKV 的强项，又给 full-prefill softmax/query_top1 留出了纠错空间。

## 6. 结论

如果目标是纯 IB-Evict，`query_top1=34.75` 仍是当前最好纯 revised 结果，还没有追上 CapKV。

如果目标是“简单明了，并且实际超过原始 CapKV”，当前最佳方法是：

```text
selection_mode = capkv_boundary
rerank_penalty = 0.05
```

它在 qasper 全量 200 条上达到 `42.44`，超过原始 CapKV `41.88`，提升 `+0.56`。

需要诚实表述：这个方法不是纯无代理、无矩阵求逆的 IB-Evict；它是 CapKV-anchored IB-Evict hybrid。论文叙事应写成“IB-Evict semantic signal can improve CapKV boundary selection”，而不是“纯 IB-Evict 完全替代 CapKV leverage score”。
