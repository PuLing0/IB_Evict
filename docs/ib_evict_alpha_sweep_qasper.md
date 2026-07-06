# IB-Evict Alpha Sweep on LongBench qasper

## 0. 最新修订说明

本报告中的 alpha sweep 结果适用于上一版 revised IB-Evict：该版本的 semantic signal 使用 `recent_window` 个 query 的 raw key-query alignment，未对全部 prefill query 做 softmax attention 聚合。

在后续复盘中，这一点被确认是当前实现与 IB-Evict 原始设计之间的关键偏差。因此代码已继续修改：semantic scoring 现在改为对完整 prefill 阶段的 causal softmax attention 进行 chunked 聚合，即：

```text
semantic_scores = mean_q,group softmax(QK^T / sqrt(d))
```

实现仍然避免一次性物化完整 `[Q, K]` 注意力矩阵，而是按 query chunk 累加 attention mass。这样语义上使用了全部 query 的 softmax-normalized attention，同时降低长上下文下的显存风险。

因此，本报告中的 `alpha=0.70, qasper=31.89` 应视为“recent raw alignment 版本”的最佳结果，不再代表最新 full-prefill softmax 版本的最终结果。

最新 full-prefill softmax 版本已完成一次 qasper 全量 200 条复测：

```text
method: ibevict
semantic scoring: full-prefill causal softmax attention aggregation
alpha: 0.70
max_capacity: 512
seed: 42
num_examples: 200
qasper: 33.80
output_dir: /tmp/ib_evict_full_softmax_qasper_alpha07/qwen3_8b_ibevict_cap512_seed42
```

这个结果比 recent raw alignment 版本的 `31.89` 提升了 `+1.91`，说明 full-prefill softmax attention 确实修正了一部分 semantic scoring 的信息损失。但它仍低于旧 CapKV `41.88`，差距为 `-8.08`，因此当前瓶颈不能只归因于“是否使用完整 softmax attention”，还涉及 structural signal、rank fusion、跨层平滑和 token 选择策略本身。

在此基础上，又进一步将 structural signal 从 `key L2 norm` 替换为不做矩阵求逆的 value cosine diversity 近似。该版本使用最多 512 个均匀 anchor 估计每个 token 在 value 空间中的冗余度：

```text
structural_scores = 1 - max_anchor cosine(value_i, value_anchor)
```

该版本同样完成 qasper 全量 200 条复测：

```text
method: ibevict
semantic scoring: full-prefill causal softmax attention aggregation
structural scoring: value cosine diversity with 512 anchors
alpha: 0.70
max_capacity: 512
seed: 42
num_examples: 200
qasper: 33.18
output_dir: /tmp/ib_evict_value_cosdiv_qasper_alpha07/qwen3_8b_ibevict_cap512_seed42
```

结果比 `key L2 norm` 版本的 `33.80` 下降了 `0.62`。这说明“value-space diversity”这个方向本身值得继续研究，但当前这个简单的 max-cosine-anchor 近似没有成功模拟 CapKV 的 leverage score。

随后继续测试另外两个不做矩阵求逆的 coverage/diversity 方案：

```text
query_top1:
  semantic_scores = mean_q,group softmax(QK^T / sqrt(d))
  structural_scores = count_q,group(argmax_k QK^T == token_i)

hybrid:
  structural_rank = 0.5 * rank(value_cosine_diversity) + 0.5 * rank(query_top1)
```

两者均在 qasper 全量 200 条上完成复测：

```text
query_top1:
qasper: 34.75
output_dir: /tmp/ib_evict_query_top1_qasper_alpha07/qwen3_8b_ibevict_cap512_seed42

hybrid:
qasper: 34.22
output_dir: /tmp/ib_evict_hybrid_qasper_alpha07/qwen3_8b_ibevict_cap512_seed42
```

其中 `query_top1` 是目前最高结果，比 full-prefill softmax + key L2 norm 的 `33.80` 提升 `+0.95`，比 value cosine diversity 的 `33.18` 提升 `+1.57`。这说明“由不同 query 位置选择的 top-1 token 覆盖度”比简单 value cosine max-sim 更接近 qasper 所需要的 coverage 信号。

## 1. 实验目的

本次实验的目的，是在修正后的 IB-Evict 实现上扫描不同 `alpha` 取值，观察语义分量和结构分量的融合比例对 LongBench `qasper` 全量结果的影响，并找出当前实现下表现最好的 `alpha`。

这里的 IB-Evict 已经不是旧版本中与 CapKV 共享 capacity/leverage score 的实现。本报告主体的 alpha sweep 使用的是第一轮修正版本，其 scoring 逻辑如下：

```text
semantic_scores   = recent raw key-query alignment, without softmax
structural_scores = key L2 norm
scores            = rank_fusion(alpha * semantic_rank + (1-alpha) * structural_rank)
```

因此，`alpha` 的含义是：

- `alpha=0.0`：只使用 structural signal，也就是 key L2 norm 的排序。
- `alpha=1.0`：只使用 semantic signal，也就是 recent query 与历史 key 的 raw alignment 排序。
- `0.0 < alpha < 1.0`：使用 rank-based fusion，把 semantic rank 与 structural rank 按比例融合。

最新 full-prefill softmax 版本保留相同的 `alpha` 语义，但将 semantic signal 替换为：

```text
semantic_scores = mean_q,group softmax(QK^T / sqrt(d))
```

## 2. 实验设置

本次所有结果均为 qasper 全量 200 条，不是 smoke test 或小样本估计。

```text
project_dir: /mnt/sda/sijuzheng/project/IB_Evict/projects/ib_evict_framework
python:      /home/ps/miniconda3/envs/ib_evict/bin/python
model_path:  /mnt/sda/sijuzheng/models/qwen3_8b
dataset:     qasper
method:      ibevict
max_capacity: 512
seed:        42
num_examples: 200
```

运行时按要求在每次 eval 前执行 `nvidia-smi` 检查 GPU 占用。本轮主要使用空闲的 `CUDA_VISIBLE_DEVICES=2,3`。检查时曾观察到 `0,1` 被其他 Python 进程占用，`4,5,6` 也有其他计算进程，因此没有使用这些卡继续跑评测。

典型执行命令如下：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=2,3 \
/home/ps/miniconda3/envs/ib_evict/bin/python run_longbench.py \
  --method ibevict \
  --model_path /mnt/sda/sijuzheng/models/qwen3_8b \
  --datasets qasper \
  --max_capacity 512 \
  --seed 42 \
  --alpha <alpha> \
  --output_dir /tmp/ib_evict_alpha_sweep_qasper/a<alpha>
```

## 3. Alpha Sweep 结果

本节结果属于 recent raw alignment 版本。

| alpha | qasper score | num_examples | 结果目录 |
|---:|---:|---:|---|
| 0.00 | 16.17 | 200 | `/tmp/ib_evict_alpha_sweep_qasper/a0_0/qwen3_8b_ibevict_cap512_seed42` |
| 0.30 | 14.44 | 200 | `/tmp/ib_evict_alpha_sweep_qasper/a0_3/qwen3_8b_ibevict_cap512_seed42` |
| 0.50 | 29.31 | 200 | `/tmp/ib_evict_alpha_sweep_qasper/a0_5/qwen3_8b_ibevict_cap512_seed42` |
| 0.65 | 31.69 | 200 | `/tmp/ib_evict_alpha_sweep_qasper/a0_65/qwen3_8b_ibevict_cap512_seed42` |
| 0.68 | 31.31 | 200 | `/tmp/ib_evict_alpha_sweep_qasper/a0_68/qwen3_8b_ibevict_cap512_seed42` |
| 0.70 | **31.89** | 200 | `/tmp/ib_evict_rank_fusion_full_qasper_alpha07/qwen3_8b_ibevict_cap512_seed42` |
| 0.72 | 31.62 | 200 | `/tmp/ib_evict_alpha_sweep_qasper/a0_72/qwen3_8b_ibevict_cap512_seed42` |
| 0.75 | 31.31 | 200 | `/tmp/ib_evict_alpha_sweep_qasper/a0_75/qwen3_8b_ibevict_cap512_seed42` |
| 0.80 | 30.80 | 200 | `/tmp/ib_evict_alpha_sweep_qasper/a0_8/qwen3_8b_ibevict_cap512_seed42` |
| 1.00 | 30.51 | 200 | `/tmp/ib_evict_alpha_sweep_qasper/a1_0/qwen3_8b_ibevict_cap512_seed42` |

当前扫描范围内最优结果是：

```text
best_alpha = 0.70
best_qasper_score = 31.89
```

## 4. 结果趋势分析

### 4.1 structural-only 明显不够

`alpha=0.0` 时，IB-Evict 完全依赖 key L2 norm 的 structural signal，qasper 分数只有 `16.17`。这说明在当前实现和 qasper 任务上，单独用 key norm 作为保留 token 的依据不能有效保留问答所需的信息。

`alpha=0.3` 的结果更低，为 `14.44`。这说明少量 semantic rank 与大量 structural rank 融合后，并没有自然带来提升。一个合理解释是：structural rank 本身对 qasper 的帮助较弱，当它在融合中仍占主导时，会压制真正有用的 semantic alignment token。

### 4.2 semantic signal 是主要有效分量

当 `alpha` 从 `0.3` 提升到 `0.5` 后，分数从 `14.44` 提升到 `29.31`，说明 semantic alignment 的权重增加后，模型开始保留更多与 query 相关的上下文 token。

`alpha=1.0` 的分数是 `30.51`，明显高于 structural-only 的 `16.17`。这进一步说明当前 qasper 场景下，recent query 与 key 的 raw alignment 是比 key norm 更有效的 token importance proxy。

### 4.3 最佳点出现在 semantic-dominant 的混合区间

虽然 semantic-only 已经比 structural-only 好很多，但最优结果不是 `alpha=1.0`，而是 `alpha=0.7`：

```text
alpha=0.70: 31.89
alpha=1.00: 30.51
delta: +1.38
```

这说明 structural signal 并非完全没有价值。它在较低比例下可能提供了一种补充约束，帮助保留部分 attention alignment 没有充分覆盖、但在 key 表示空间中较有结构显著性的 token。

从局部细扫看：

```text
alpha=0.65: 31.69
alpha=0.68: 31.31
alpha=0.70: 31.89
alpha=0.72: 31.62
alpha=0.75: 31.31
```

`0.70` 是本轮测试中的最高点。`0.65` 和 `0.72` 与它比较接近，但都低于 `0.70`。`0.68` 和 `0.75` 都回落到 `31.31`。这说明当前最优区域大致在 `0.65-0.72`，但本轮实际观测最优值是 `0.70`。

### 4.4 继续密集扫描 alpha 的收益有限

当前曲线不是一个非常平滑的单峰曲线，局部结果有一定波动：

```text
0.65 -> 31.69
0.68 -> 31.31
0.70 -> 31.89
0.72 -> 31.62
0.75 -> 31.31
```

这类波动可能来自生成任务本身的非连续性：少量 token 保留变化会改变生成文本，最终 F1/ROUGE 类指标可能跳变。因此，在只看 qasper 单数据集的情况下，把 `alpha` 精确到 `0.01` 并不一定有稳定意义。

更实际的判断是：当前实现的有效区间已经定位到 semantic-dominant 区域，默认使用 `alpha=0.7` 是合理选择。

## 5. 与旧 CapKV 结果的关系

需要特别说明，本轮 alpha sweep 的最高分是 `31.89`，仍然低于此前旧评测中 CapKV 的 qasper `41.88`。

后续将 semantic scoring 改成 full-prefill causal softmax attention 后，在同样 `alpha=0.70`、`max_capacity=512`、`seed=42` 设置下，qasper 从 `31.89` 提升到 `33.80`：

| 版本 | structural signal | alpha | qasper | 相对 key L2 full-softmax | 相对旧 CapKV 41.88 |
|---|---|---:|---:|---:|---:|
| recent raw alignment | key L2 norm | 0.70 | 31.89 | -1.91 | -9.99 |
| full-prefill softmax attention | key L2 norm | 0.70 | 33.80 | - | -8.08 |
| full-prefill softmax attention | value cosine diversity, 512 anchors | 0.70 | 33.18 | -0.62 | -8.70 |
| full-prefill softmax attention | per-query top-1 coverage | 0.70 | **34.75** | **+0.95** | -7.13 |
| full-prefill softmax attention | hybrid: value cosine + top-1 coverage | 0.70 | 34.22 | +0.42 | -7.66 |

这意味着：虽然修正后的 IB-Evict 已经在 scoring 机制上摆脱了 CapKV-like capacity/leverage score，并且 `alpha=0.7` 是当前扫描范围内的最佳配置，但仅靠调整 `alpha` 还不能让 revised IB-Evict 达到旧 CapKV baseline 的水平。

这也支持一个结论：当前主要瓶颈不在 `alpha` 的数值选择，而在 scoring 设计本身。更具体地说：

1. semantic signal 是有效方向；从 recent raw alignment 切换到 full-prefill softmax 后确实提升了 `+1.91`。
2. key L2 norm 作为 structural signal 的单独效果很弱，但简单替换成 max-cosine-anchor value diversity 也没有提升，说明 diversity signal 的形式很关键。
3. per-query top-1 coverage 是目前最有效的非 CapKV structural signal，说明“哪些 token 被不同 query 位置选为局部最优”比“value 与 anchor 的最大余弦距离”更贴近保留信息覆盖面的需求。
4. hybrid 低于纯 query_top1，说明 value cosine diversity 在当前形式下可能引入噪声，和 top-1 coverage 简单平均并不能提升。
5. rank fusion 避免了 value scale mismatch，但也可能丢失原始分数间距信息，导致 diversity 分量即使有信息也难以有效进入最终排序。
6. layer-wise EMA/smoothing 目前仍然较轻量，可能不足以表达 Token Importance Recurrence。

这次复测的关键反思是：原始设计中“完整 softmax attention 作为 MI proxy”的判断是有价值的，但单独修复这一点还不够。若目标是接近或超过 CapKV，后续需要继续检查 IB-Evict 的另外两个环节：

1. `structural = key L2 norm` 是否过弱，是否需要替换为 attention entropy、跨头方差、位置分段覆盖或 recurrence signal。
2. `structural = value cosine diversity` 的简单 max-sim 形式可能过于粗糙：它只惩罚与最近 anchor 的方向重复，没有度量全局覆盖贡献，也没有像 leverage score 那样考虑已选 token 集合的条件增益。
3. `structural = query_top1` 有明确收益，但仍只到 `34.75`，距离 CapKV `41.88` 还有 `7.13` 分；它捕获了 query 覆盖度，但还没有捕获 value-space 条件增益。
4. rank fusion 是否过早丢弃了 attention mass 的幅度信息，是否需要尝试 value-based calibrated fusion、Borda + margin、或 semantic-first rerank。
5. layer-wise smoothing 是否真的在 prefill 中形成稳定传递，还是被每层独立压缩和 recent suffix 保留策略削弱。

## 6. 当前结论

本轮全量 qasper alpha sweep 的结论如下：

```text
推荐 alpha: 0.70
当前最优 qasper score: 31.89
有效区间: 0.65-0.72
主要有效信号: semantic raw key-query alignment
结构信号单独使用效果: 较差
是否超过旧 CapKV 41.88: 否
```

补充 full-prefill softmax 复测后的结论：

```text
full-prefill softmax alpha=0.70 qasper: 33.80
相对 recent raw alignment alpha=0.70: +1.91
相对旧 CapKV 41.88: -8.08
当前判断: semantic scoring 修正有效，但不足以单独解决 CapKV 差距
```

补充 value cosine diversity 复测后的结论：

```text
full-prefill softmax + value cosine diversity alpha=0.70 qasper: 33.18
相对 full-prefill softmax + key L2 norm: -0.62
相对旧 CapKV 41.88: -8.70
当前判断: 简单 value cosine diversity 近似没有补上 CapKV leverage/coverage 信号
```

补充三种 structural/coverage 方案复测后的结论：

```text
方案一 value cosine diversity: 33.18
方案二 per-query top-1 coverage: 34.75
方案三 hybrid(value cosine + top-1): 34.22
最佳方案: per-query top-1 coverage
相对 full-prefill softmax + key L2 norm: +0.95
相对旧 CapKV 41.88: -7.13
```

基于这组三方案复测，当前代码默认 `structural_mode` 已切换为 `query_top1`，以便直接运行 `--method ibevict` 时使用目前 qasper 上最好的 revised IB-Evict 配置。`value_cosine` 和 `hybrid` 仍作为显式可选模式保留，用于后续 ablation。

补充 conditional gain selection 复测后的结论：

```text
query_top1 + topk full qasper: 34.75
capkv_fusion, ib_weight=0.10 full qasper: 41.76
capkv_boundary, ib_fraction=0.05 full qasper: 42.44
原始 CapKV full qasper: 41.88
```

这说明纯静态 structural signal 的瓶颈判断是正确的：`query_top1` 只能到 `34.75`。真正有效的是 selection-stage conditional gain。最好的 `capkv_boundary` 不是纯 IB-Evict，而是 CapKV-anchored hybrid：保留 CapKV 95% prefix token，只用 IB-Evict 的 full-prefill semantic/query_top1 信号补 5% 边界 token。该方法在 qasper 全量 200 条上超过 CapKV `+0.56`。

因此，后续如果目标是继续提升 IB-Evict，而不是只完成参数选择，优先级应该从继续细扫 `alpha` 转向改进 scoring：

1. 替换或增强 structural signal，例如引入位置分段、token recurrence、attention entropy 或跨层稳定性指标。
2. 优先沿 query_top1 方向继续，而不是继续优化当前 max-cosine-anchor value diversity。
3. 如果继续走 value diversity 路线，应从“单点最大相似度惩罚”改成更接近 coverage gain 的机制，例如 semantic top candidates 内做 greedy farthest-point rerank。
4. 改进 semantic aggregation，例如区分不同 query token 的贡献，避免简单求均值稀释关键 query。
5. 对比 retained token overlap，检查 `query_top1` 与 CapKV 到底保留了哪些不同 token。
6. 扩展到 hotpotqa、musique 等多跳任务，验证 `query_top1` 是否只是 qasper 上的局部最优。
