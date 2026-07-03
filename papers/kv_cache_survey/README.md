# KV Cache Optimization Survey Papers Collection

本文件夹专门收集关于 KV Cache 优化的 **综述 (Survey/Review)** 论文，分为两大类：
- **Recent (近期, 2025+)**：2025年及以后发表的 survey/综述论文
- **Classic (经典高引)**：广泛引用的经典综述论文（发表时间早于 2025 年）

> ⚠️ 注意：本文件夹仅收录综述论文（Survey/Review/Taxonomy），不含 FlashAttention、PagedAttention、H2O 等方法论文。

---

## 📁 Recent Surveys (2025+) — 7 篇

### 1. A Survey on Large Language Model Acceleration based on KV Cache Management
- **Authors**: Haoyang Li, Yiming Li, Anxin Tian, Tianhao Tang, Zhanchao Xu, Xuejia Chen, Nicole Hu, Wei Dong, Qing Li, Lei Chen
- **Venue**: **TMLR 2025**
- **arXiv**: [2412.19442](https://arxiv.org/abs/2412.19442)
- **File**: `Li_2024_A_Survey_on_LLM_Acceleration_based_on_KV_Cache_Management.pdf`
- **Description**: 目前最全面的 KV Cache 管理综述。按 token-level (selection, budget, merging, quantization, low-rank)、model-level (架构/注意力创新)、system-level (内存/调度/硬件) 三层分类。
- **GitHub**: https://github.com/TreeAI-Lab/Awesome-KV-Cache-Management

### 2. KV Cache Compression for Inference Efficiency in LLMs: A Review
- **Venue**: arXiv, Aug 2025
- **arXiv**: [2508.06297](https://arxiv.org/abs/2508.06297)
- **File**: `KV_Cache_Compression_for_Inference_Efficiency_Review_2025.pdf`
- **Description**: 系统审视 KV cache 压缩技术：token 选择策略、量化、注意力压缩。提出混合优化、自适应动态策略、软硬件协同设计等未来方向。

### 3. KV Cache Optimization Strategies for Scalable and Efficient LLM Inference
- **Authors**: Yichun Xu, Navjot K. Singh
- **Venue**: arXiv, Mar 2026
- **arXiv**: [2603.20397](https://arxiv.org/abs/2603.20397)
- **File**: `Xu_2026_KV_Cache_Optimization_Strategies.pdf`
- **Description**: 五方向综述：cache eviction、compression、hybrid memory、novel attention、combination strategies。涵盖 H2O, SnapKV, Ada-KV, KIVI 等代表性方法。

### 4. Towards Efficient Large Language Model Serving: A Survey on System-Aware KV Cache Optimization
- **Authors**: Jiantong Jiang, Peiyu Yang, Rui Zhang, Feng Liu
- **Venue**: **ACL 2026 Findings**
- **ACL Anthology**: [2026.findings-acl.1916](https://aclanthology.org/2026.findings-acl.1916.pdf)
- **File**: `Jiang_2025_System-Aware_KV_Cache_Optimization.pdf`
- **Description**: 系统层 KV cache 优化 (sKis)：KV-centric scheduling、pipelining & overlapping、hardware-aware execution。涵盖 Mooncake, LayerKV, AsyncKV, disaggregated inference。
- **GitHub**: https://github.com/jjiantong/Awesome-KV-Cache-Optimization

### 5. A Survey of LLM Inference Systems
- **Venue**: arXiv, Jun 2025
- **arXiv**: [2506.21901](https://arxiv.org/abs/2506.21901)
- **File**: `Survey_of_LLM_Inference_Systems_2025.pdf`
- **Description**: 更广泛的 LLM 推理系统综述。从 operator/algorithm → model optimization → memory management (含 KV cache eviction/offloading/quantization) → disaggregated inference。

### 6. Key, Value, Compress: A Systematic Exploration of KV Cache Compression Techniques
- **Venue**: IEEE CICC 2025
- **arXiv**: [2503.11816](https://arxiv.org/abs/2503.11816)
- **File**: `Key_Value_Compress_Systematic_Exploration_2025.pdf`
- **Description**: 对 KV cache 压缩技术的系统性探索。

### 7. Survey on KV Cache Compression Methods for Large Language Model Inference (面向大语言模型推理的KV缓存压缩方法综述)
- **Authors**: Hu Shipeng, Zhang Guangyan, Zheng Weimin — 清华大学
- **Venue**: **计算机研究与发展 (CCF-A 中文期刊)**, 2026, 63(4): 1021-1038
- **DOI**: [10.7544/issn1000-1239.202550461](https://crad.ict.ac.cn/en/article/doi/10.7544/issn1000-1239.202550461)
- **File**: `Hu_2026_KV_Cache_Compression_Survey_CRAD.pdf`
- **Description**: 中文综述，将 KV cache 压缩分为五类：merge-based、quantization-based、token eviction-based、sharing-based、attention head pruning-based。

---

## 📁 Classic Surveys (High Citation) — 4 篇

### 1. A Survey of Large Language Models
- **Authors**: Wayne Xin Zhao, Kun Zhou, Junyi Li, et al.
- **Venue**: arXiv 2023 (continuously updated)
- **arXiv**: [2303.18223](https://arxiv.org/abs/2303.18223)
- **File**: `Zhao_2023_A_Survey_of_Large_Language_Models.pdf`
- **Citations**: 2000+ 🔥
- **Description**: LLM 领域最权威的综述之一，144 页，涵盖预训练、微调、推理、评估。包含 KV cache 等推理优化的讨论。

### 2. Efficient Transformers: A Survey
- **Authors**: Yi Tay, Mostafa Dehghani, Dara Bahri, Donald Metzler
- **Venue**: **ACM Computing Surveys**, 2022
- **arXiv**: [2009.06732](https://arxiv.org/abs/2009.06732)
- **File**: `Tay_2022_Efficient_Transformers_A_Survey.pdf`
- **Citations**: 2000+ 🔥
- **Description**: Transformer 效率优化的奠基性综述，涵盖固定模式 (Fixed Patterns)、可学习模式 (Learnable Patterns)、低秩/核方法、Memory 优化等。是理解 KV cache 压缩（MQA/GQA 等架构层面优化）的重要前置阅读。

### 3. Efficient Large Language Models: A Survey
- **Authors**: Zhongwei Wan, Xin Wang, Che Liu, et al.
- **Venue**: **TMLR 2024**
- **arXiv**: [2312.03863](https://arxiv.org/abs/2312.03863)
- **File**: `Wan_2024_Efficient_LLMs_A_Survey.pdf`
- **Citations**: 500+
- **Description**: 高效 LLM 综述，从 model/data/system 三个层面分类，包含 KV cache 优化（GQA/MQA、PagedAttention、FlashAttention）的全面讨论。

### 4. A Survey on Efficient Inference for Large Language Models
- **Authors**: Zixuan Zhou, Xuefei Ning, Ke Hong, et al.
- **Venue**: arXiv, 2024
- **arXiv**: [2404.14294](https://arxiv.org/abs/2404.14294)
- **File**: `Zhou_2024_Survey_Efficient_Inference_LLMs.pdf`
- **Citations**: 200+
- **Description**: LLM 高效推理综述。从 model size、attention quadratic complexity、auto-regressive decoding 三大瓶颈出发，按 data-level、model-level、system-level 组织。

---

## 📊 Summary

| 类别 | 数量 | 说明 |
|------|------|------|
| Recent (2025+) | 7 篇 | 2025年后发表的 KV Cache 相关综述 |
| Classic (高引) | 4 篇 | 高被引经典综述（2022–2024） |
| **总计** | **11 篇** | ~22 MB |

## 🔗 Related Resources

- [Awesome KV Cache Management (TreeAI-Lab)](https://github.com/TreeAI-Lab/Awesome-KV-Cache-Management)
- [Awesome KV Cache Optimization (jjiantong)](https://github.com/jjiantong/Awesome-KV-Cache-Optimization)
- [Awesome LLM KV Cache (Zefan-Cai)](https://github.com/Zefan-Cai/Awesome-LLM-KV-Cache)
- [Awesome LLM Inference (xlite-dev)](https://github.com/xlite-dev/Awesome-LLM-Inference)
- [Awesome LLM Compression (HuangOwen)](https://github.com/HuangOwen/Awesome-LLM-Compression)

---

*Last updated: 2026-07-03*
