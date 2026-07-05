## 任务

从零构建一个最小化 KV Cache 驱逐评测框架。本仓库根路径为 `./`（即 `/Users/sijuzheng/research/2026-Q1/project/IB_Evict/`），目标项目创建在 `./projects/ib_evict_framework/` 下。所有文件路径均为相对于仓库根路径的相对路径。

**目标项目路径**：`./projects/ib_evict_framework/`

## 参考资源

| 资源 | 相对路径（相对于仓库根路径） |
|------|------|
| 参考项目（取其数据、评分、prompt 模板） | `./projects/KVCache-Factory/` |
| 代码构造计划文档（完整模块设计、接口定义、数据流） | `./docs/code_plan.md` |
| KVCache-Factory 源码分析文档 | `./docs/KVCache-Factory_analysis.md` |
| CapKV vs IB-Evict 方法对比文档 | `./docs/CapKV_and_IB_Evict_analysis.md` |

## 做什么

构建一个 **~700 行的轻量框架**，用于评测 CapKV 和 IB-Evict 两种 KV Cache 驱逐方法在 Qwen3-8B-Instruct 上的 LongBench 性能。该框架是对 KVCache-Factory 的极度精简版：保留其数据、评分函数和评测循环骨架，扔掉 16 种方法、量化、合并、可视化等冗余模块，用新版 transformers（≥4.51，原生支持 Qwen3）重写 Monkeypatch。

**严格按照 `./docs/code_plan.md` 中的模块设计来实现**。该文档包含每个模块的完整接口定义、核心代码片段、数据流图和实现顺序。

关键原则：
- 只做 CapKV + IB-Evict + FullKV 三种方法
- 只用 SDPA 一个 attention 路径（PyTorch 内置，所有 GPU 通用）
- 用新版 transformers 原生支持 Qwen3，不再锁死 4.44.2
- Monkeypatch 用工厂函数消除冗余（一种方法 = 一个函数调用，不需要每种方法写独立 forward）
- 从 KVCache-Factory 直接复制 LongBench 数据（`data/LongBench/*.jsonl`）、评分函数（`eval.py` + `metrics.py`）、prompt 模板（`model2prompt` 字典）

## 不要做什么

- 不要照搬 KVCache-Factory 的 `monkeypatch.py` + `llama_model.py`（~3500 行，16 种方法 × 3 种 attention × 2 种架构的组合爆炸）
- 不要包含量化（`quantization.py`）、KV 合并（`merge_kv`）、可视化（`viztools`）
- 不要支持 Flash Attention 2 和 Eager 路径（只保留 SDPA）
- 不要手写 Chat Template（用 `tokenizer.apply_chat_template()` 自动处理）

## 实现顺序

1. **复制静态资源**：从 `./projects/KVCache-Factory/` 复制 `data/LongBench/`（全部 JSONL 文件）、`eval.py`、`metrics.py` 到 `./projects/ib_evict_framework/`
2. **创建 `ib_evict/utils.py`**（在 `./projects/ib_evict_framework/` 下）：`repeat_kv()` 等工具函数
3. **创建 `ib_evict/capkv.py`**：`CapKVCluster` 类（按 `./docs/code_plan.md` 3.2 节的接口定义和代码片段）
4. **创建 `ib_evict/ibevict.py`**：`IBEvictCluster` 类（按 `./docs/code_plan.md` 3.3 节的接口定义和代码片段）
5. **创建 `ib_evict/attention.py`**：Monkeypatch 引擎（工厂函数 `_make_attention_forward()` + `apply_patch()` + `_detect_arch()` + `_get_attention_classes()`）
6. **创建 `run_longbench.py`**：精简版主入口（~200 行，按 `./docs/code_plan.md` 3.6 节的接口设计）
7. **验证**：先 `FullKV` 跑 `qasper` 确认分数与 CapKV 论文对齐，再 `CapKV` 跑同数据集对比 Table 1，最后 `IB-Evict` 验证优于 CapKV

## 约束

- **每完成一个步骤（代码编写或验证），立即 git commit**，commit message 写明步骤编号和内容（如 "step3: add CapKVCluster"），确保每一步都有可回溯的版本记录
- **写测试代码时务必确保测试能真正验证代码完成度**：测试必须覆盖核心逻辑路径，不允许写形如 `assert True` 的空壳测试
- **禁止为通过测试而写死返回值**：代码必须实现真实的算法逻辑，不得用硬编码、mock 或固定接口来应付测试。例如 CapKVCluster.update_kv() 必须实际执行 leverage score 计算和 top-K 选择，不能直接返回输入的切片

## 验收

全部步骤完成后，执行以下三条命令验证三种方法均能正常跑通。模型路径为本地已下载的 Qwen3-8B-Instruct：

```bash
# 模型路径
MODEL=/mnt/sda/sijuzheng/models/qwen3_8b

# 1. FullKV（无压缩 baseline）
python run_longbench.py --method fullkv --model_path $MODEL --datasets qasper --max_capacity -1 --seed 42

# 2. CapKV（baseline 复现）
python run_longbench.py --method capkv --model_path $MODEL --datasets qasper --max_capacity 512 --seed 42

# 3. IB-Evict（本工作提出的新方案）
python run_longbench.py --method ibevict --model_path $MODEL --datasets qasper --max_capacity 512 --seed 42
```

**验收通过标准**：
- 三条命令均无报错完成
- CapKV 在 qasper 上的分数与 CapKV 论文 Table 1 中 Qwen3-8B 在对应压缩率下的分数基本一致
- IB-Evict 的分数不低于 CapKV 同压缩率下的分数
