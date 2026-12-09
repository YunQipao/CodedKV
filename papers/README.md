# 参考论文与工程资料（2026-12-09）

本目录保存可核验的论文入口和证据笔记，不混放其他项目结果。容器尝试获取 arXiv PDF 时 DNS 失败；未将网页摘要冒充 PDF，也未声称已下载全文。后续可按合法开放渠道下载原文并登记 SHA256、版本、许可和阅读位置。

- [ECPrefix: Erasure-Coded Prefix KV Cache for Optimizing Load Balancing in Large Language Model Serving](https://63dac.conference-program.com/presentation/?id=RESEARCH1632&sess=sess140) — 2026 · DAC（会议记录及作者页核验）；A：官方会议摘要、作者实验室介绍；全文未获取
- [EC-Cache: Load-Balanced, Low-Latency Cluster Caching with Online Erasure Coding](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/rashmi) — 2016 · OSDI；A：官方摘要
- [Compute Or Load KV Cache? Why Not Both? (Cake)](https://proceedings.mlr.press/v267/jin25d.html) — 2025 · ICML；A：正式摘要 + [作者 HTML 全文](https://arxiv.org/html/2410.03065) §4、§5.1、§5.7
- [GhostServe: A Lightweight Checkpointing System in the Shadow for Fault-Tolerant LLM Serving](https://proceedings.mlsys.org/paper_files/paper/2026/hash/d99e8e80a6c41e148db686918dd7eab3-Abstract-Conference.html) — 2026 · MLSys；A：正式摘要 + [HTML 正文](https://arxiv.org/html/2605.00831v1) §4.2 Algorithm 2、§6.1、§6.2
- [CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion](https://doi.org/10.1145/3689031.3696098) — 2025 · EuroSys；A：正式摘要 + [HTML 正文](https://arxiv.org/html/2405.16444v3) §4–5 目录和摘要；实验信息以作者页为准
- [Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot](https://www.usenix.org/conference/fast25/presentation/qin) — 2025 · FAST；A：官方摘要；官方开源文档
- [LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference](https://arxiv.org/abs/2510.09665) — 2025 · arXiv 预印本（本轮不宣称正式会议）；B：作者摘要；C：官方仓库
- [CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving](https://doi.org/10.1145/3651890.3672274) — 2024 · SIGCOMM；A：正式摘要、[作者研究页](https://www.microsoft.com/en-us/research/publication/cachegen-fast-context-loading-for-language-model-applications-via-kv-cache-streaming/)
- [Bidaw: Enhancing Key-Value Caching for Interactive LLM Serving via Bidirectional Computation–Storage Awareness](https://www.usenix.org/conference/fast26/presentation/hu-shipeng) — 2026 · FAST；A：正式摘要
- [SYMPHONY: Enabling Compute-Memory Disaggregation in LLM Serving Systems](https://www.usenix.org/conference/nsdi26/presentation/agarwal) — 2026 · NSDI；A：正式摘要
- [KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b7971d31a7d5eb0f1eed2f8f6f368195-Abstract-Conference.html) — 2025 · NeurIPS；A：正式摘要及仓库
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://doi.org/10.1145/3600006.3613165) — 2023 · SOSP；A：正式摘要
- [SGLang: Efficient Execution of Structured Language Model Programs](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html) — 2024 · NeurIPS；A：正式摘要
- [C2DN: How to Harness Erasure Codes at the Edge for Efficient Content Delivery](https://www.usenix.org/conference/nsdi22/presentation/yang-juncheng) — 2022 · NSDI；A：官方摘要
- [COAR: Computation-Aware Erasure-Coded Repair in Storage Clusters for Distributed Data Analytics](https://stlab.wnlo.hust.edu.cn/nr.jsp?urltype=news.NewsContentUrl&wbnewsid=2040&wbtreeid=1046) — 2026 · ICDCS；A：作者实验室报告 + [作者书目](https://yuchonghu.com/publications.html)；全文未读
- [CacheSlide: Unlocking Cross Position-Aware KV Cache Reuse for Accelerating LLM Serving](https://www.usenix.org/conference/fast26/presentation/liu-yang) — 2026 · FAST；A：官方摘要
- [Multi-tier dynamic storage of KV cache for LLM inference under resource-constrained conditions](https://doi.org/10.1007/s40747-025-02200-4) — 2026 · Complex & Intelligent Systems（期刊 DOI）；A：出版者 HTML 中策略模块及 Fig.14 描述；年份以出版页最终核对
- [ReKV: Overlapping Quantized KV Transfer and Suffix Recomputation](https://arxiv.org/abs/2611.08770) — 2026 · arXiv 预印本；B：检索返回作者论文摘要（镜像）；未核验正式发表
- [When Fancy Eviction Fails: Rethinking Cache Replacement For LLM Prefix Reuse](https://arxiv.org/abs/2609.28870) — 2026 · arXiv 预印本；B：作者摘要
- [DéjàVu: KV-cache Streaming for Fast, Fault-tolerant Generative LLM Serving](https://proceedings.mlr.press/v235/strati24a.html) — 2024 · ICML；A：正式摘要
- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) — 2024 · OSDI；A：正式摘要


## 工程证据：独立于正式论文计数

1. **Generalized KV Cache Reuse**，vLLM RFC #25950（2025-09-30）。[正文与评论](https://github.com/vllm-project/vllm/issues/25950)。提出非连续有效 KV 的复用、Query-Hole、原位置 mask 和 Token×Layer 细化。2026-01-12 评论报告借助辅助请求实现 hole recompute（可能重复 HBM→SRAM 读取）；2026-05-16 stale 自动关闭。不是已合入的通用接口。
2. **Holemiss**，vLLM RFC #65172（2026-11-02；2026-12-07 更新）。[RFC](https://github.com/vllm-project/vllm/issues/65172)；[Ascend 伴随 RFC](https://github.com/vllm-project/vllm-ascend/issues/20692)；[CUDA 实验 PR](https://github.com/vllm-project/vllm/pull/70627)；[研究原型固定提交](https://github.com/valvarl/vllm/tree/20d65ec712faee98f6755bc840605ad285c73085/rfc-artifacts/holemiss-v1)。开发者报告：Qwen3-32B/Ascend 910C TP2，65,536 Token 中缺失 128 Token layer-addressable 对象，64 个 greedy 输出 Token 与 no-cache 参考一致；128K TP8 敏感性实验受影响 TTFT 中位数 19.83→2.55s，每策略 5 个受影响样本，全部 58 offered 请求联合 SLO 22→57 个；B300 并发 128 rare miss 下 p95 TTFT 1.70→1.41→1.32s（suffix/repair/repair batching），每值三次运行各自 p95 的中位数、每运行 62 受影响请求；整体 throughput ±2%。这些是上一轮直接查询 GitHub 的开发者数据，本轮重查 RFC 确认该技术仍为公开研究方案；不是独立复现，不可推广到 4090/A100、任意 disjoint hole、任意 connector，也不保证 bitwise KV。
3. **实现状态**：[#68139](https://github.com/vllm-project/vllm/pull/68139) 报告接口、[#68140](https://github.com/vllm-project/vllm/pull/68140) 调度生命周期、[#68377](https://github.com/vllm-project/vllm/pull/68377) worker、[#71827](https://github.com/vllm-project/vllm/pull/71827) 多区域、[#7012 LMCache](https://github.com/LMCache/LMCache/pull/7012) coverage，最新 RFC 快照仍描述 open/draft、qualified 组合有限；不声称各 PR 独立核对合并状态。下一阶段在 pinned research commit 上复现，先支持单连续洞、标准全注意力、TP1；无法移植则独立 HF 原型，不用 stable vLLM 默认支持来假定可行。
4. **vLLM APC 官方文档**：[Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) 明确 longest contiguous full-block prefix；block hash 覆盖之前 Token，模型/adapter/position/cache format 必须一致。官方 [Mooncake connector/store 指南](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/deployment/integrations/vllm/kv-cache-storage.md) 已支持共享外存，本文不假定生产已有 noncontiguous repair。
5. **数值一致性**：[Thinking Machines Lab 2025](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) 与 [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) 提醒 batch/归约/计算路径变化可破坏逐位一致。EC 仅处理同版本已验证原始字节；replay 新值标记为新的物理版本，不得用于旧 parity 或不经审核写回跨请求共享缓存。
6. **真实负载**：[vLLM × Mooncake 2026-05-06](https://vllm.ai/blog/2026-05-06-mooncake-store) 提供 610 个 Codex/SWE-bench Pro traces 的分析及数据入口，报告跨轮上下文增长/复用；[Mooncake 官方 trace 入口](https://kvcache-ai.github.io/Mooncake/index.html)。这些 trace 不自动提供节点拥塞、故障率、真实 KV 张量或完整 Token，不能拿长度/哈希当文本做质量验证；检查字段、时间单位、block size、许可、版本及 hash 语义。
