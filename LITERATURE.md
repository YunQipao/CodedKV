# CodedKV-Read（课题一）：文献调研与创新性核查


**证据分级与阅读声明（2026-12-09）：** A=正式出版/会议官网或作者机构可核验信息（不等于独立复现），B=公开预印本，C=RFC/工程文档/技术报告。标记“摘要”只使用摘要及所列公开资料，绝不视为通读全文；标记 HTML 章节是实际查看过的部分，非全部附录/审稿/代码复现。具体模型、benchmark、代码或数字无法核验的标为待核实，不根据标题猜测。结果均为原作者报告，数字不跨任务硬比较。检索经公开 Web（USENIX/PMLR/NeurIPS/ACM/arXiv、作者实验室和 GitHub），并继承先前 LOG.md；不声称穷尽 Scholar、Semantic Scholar 或 OpenReview。项目尚未运行任何实验。

## 1. 领域图谱与检索策略

目标是外部同一上下文 Prefix KV 的正常读取。传统 EC-Cache / ECPrefix 提供同预算下多条读取路径，Cake/CacheGen/MTDS 提供计算-加载替代，Holemiss 提供可信非连续状态的局部重算。Mooncake/LMCache 是部署环境，Bidaw/SYMPHONY/KVFlow 提供调度和热点缓存强基线，C2DN/COAR 说明一般编码调度与资源联合优化早已存在。问题限定为有效缓存对象慢/不可达，不涉及跨模型 KV、上下文改变、直接在 parity 上做 Attention。

实际查询（按主题归并，不是精确检索日志导出）：
- ECPrefix erasure-coded prefix KV cache DAC 2026 full text / code；EC-Cache late binding
- KV cache compute or load Cake, CacheGen, selective recomputation, Bidaw, SYMPHONY, MTDS
- vLLM Generalized KV Cache Reuse / Holemiss / CacheBlend / CacheSlide
- LLM KV fault tolerance GhostServe DéjàVu；Mooncake LMCache agent traces
- erasure coded cache partial recovery load balancing C2DN；COAR computation-aware repair；反向检索 ECPrefix + Query-Hole / Cake

## 2. 核心文献（21 项，含正式论文、预印本及综述；工程 RFC 另列）

| 技术路线 | 文献编号（本文件） |
|---|---|
| 编码缓存、修复与正常负载均衡 | 01, 02, 14, 15 |
| 计算—加载替代、选择性复用 | 03, 05, 08, 16–19 |
| LLM 存储、引擎及调度 | 06, 07, 09–13, 21 |
| LLM 故障恢复 | 04, 20 |

### [01] ECPrefix: Erasure-Coded Prefix KV Cache for Optimizing Load Balancing in Large Language Model Serving

- 发表：2026 · DAC（会议记录及作者页核验）；[来源](https://63dac.conference-program.com/presentation/?id=RESEARCH1632&sess=sess140)。
- 阅读与核验：A：官方会议摘要、作者实验室介绍；全文未获取。
- 问题与方法：热点 Prefix 按 profile 组织对象，编码分布到多节点，自适应条带、流水读取。
- 已报告发现：作者报告 TTFT 最多降低 52.3%；对照、分母与配置未核实，不可直接外推。
- 模型/数据/基准/指标：多种 LLM；具体模型、trace、并行度、编码参数、指标定义及分位数未核实。
- 代码与复现：本轮未找到官方公开仓库；[实验室介绍](https://storage.hust.edu.cn/info/1014/2001.htm)；[作者出版列表](https://yuchonghu.com/publications.html)。先取得全文与 artifact，再决定复现。
- 与本课题关系：A 的首要直接竞争者；B 必查其 adaptive striping 是否隐含非均等保护。不能把正常 parity 读取、自适应条带、流水化作为首次创新。

### [02] EC-Cache: Load-Balanced, Low-Latency Cluster Caching with Online Erasure Coding

- 发表：2016 · OSDI；[来源](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/rashmi)。
- 阅读与核验：A：官方摘要。
- 问题与方法：在线按对象编码；late binding 从任意 k 个返回的分片恢复。
- 已报告发现：同内存对比选择性复制，负载均衡改善超过 3×、中位及尾部读延迟改善超过 2×，额外带宽约 10%。
- 模型/数据/基准/指标：通用分布式对象缓存；原始 workload、节点与 k/r 细节待正文复核；无 LLM。
- 代码与复现：官方论文页提供原文；未确认官方代码。
- 与本课题关系：A 的编码读取基线；B 的热点/布局对照。必须计入超额请求与解码开销。

### [03] Compute Or Load KV Cache? Why Not Both? (Cake)

- 发表：2025 · ICML；[来源](https://proceedings.mlr.press/v267/jin25d.html)。
- 阅读与核验：A：正式摘要 + [作者 HTML 全文](https://arxiv.org/html/2410.03065) §4、§5.1、§5.7。
- 问题与方法：利用前部 Token 重算便宜、后部更贵的规律，从头重算、从尾加载，双向交会；解码与普通 prefill 优先。
- 已报告发现：报告平均 2.6× TTFT 加速（相对纯计算及纯加载方法）；自适应调度示例吞吐提升 26%。已明确证明位置异质性，不能当作我们的首次发现。
- 模型/数据/基准/指标：LongAlpaca-7B/13B、Llama-3.1-8B/70B（70B FP8 权重）、BF16 KV；LongChat、TriviaQA、NarrativeQA 和长度采样合成提示；A100 80GB/H100；§5.1 通过延迟模拟 I/O 带宽；TTFT。
- 代码与复现：论文附录 B 描述 LMCache/vLLM 修改；本轮未找到可核验的独立官方 Cake 代码，须联系作者或按论文实现，原设 vLLM 0.6.2/LMCache 0.1.4。
- 与本课题关系：A 否决性基线；B 位置重算成本基线。non-prefix caching requests 在其 §4 指无保存 prefix 的请求，并非已证明任意中间 hole 修复；不能误读摘要。

### [04] GhostServe: A Lightweight Checkpointing System in the Shadow for Fault-Tolerant LLM Serving

- 发表：2026 · MLSys；[来源](https://proceedings.mlsys.org/paper_files/paper/2026/hash/d99e8e80a6c41e148db686918dd7eab3-Abstract-Conference.html)。
- 阅读与核验：A：正式摘要 + [HTML 正文](https://arxiv.org/html/2605.00831v1) §4.2 Algorithm 2、§6.1、§6.2。
- 问题与方法：TP 流式 KV checkpoint，GPU 生成校验并写 host；先重算前部 chunk，再从存活 GPU 与 CPU parity 恢复剩余 chunk，可并行。
- 已报告发现：作者报告 checkpoint/recovery 单 batch 最多 2.7×/2.1× 加速、median response 1.2×；并非本研究正常读取场景的收益。
- 模型/数据/基准/指标：8×H200 NVLink；LLaMA-3-8/70B、GPT-OSS-20/120B、DeepSeek-R1-32B，FP16；Medha 生成混合请求，4K–1M、batch 4–64、注入故障；恢复、P50/P99、EITR/MTTR。
- 代码与复现：[官方 artifact](https://github.com/project-ghostserve/26mlsys-AE-GhostServe) README 为 RDP benchmark（示例 TP8），requirements 有 SGLang 0.5.1、FlashInfer 0.3.1；不声称全系统可直接复现。
- 与本课题关系：两课题均需排除普通 EC+重算的重复；其主要是机内可重启 GPU，不能把我们的外存缓慢或对象失效等同整 GPU 故障。

### [05] CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion

- 发表：2025 · EuroSys；[来源](https://doi.org/10.1145/3689031.3696098)。
- 阅读与核验：A：正式摘要 + [HTML 正文](https://arxiv.org/html/2405.16444v3) §4–5 目录和摘要；实验信息以作者页为准。
- 问题与方法：独立文档 KV 拼接时，按 KV 偏差挑选少量 Token 重算并与逐层加载重叠。
- 已报告发现：作者报告相对完整重算 TTFT 2.2–3.3×、吞吐 2.8–5×；是任务质量接近，不是逐字节等价。
- 模型/数据/基准/指标：三种开源模型、四种任务数据集；具体实验组合待 §7 全量核实；TTFT、吞吐、任务质量。
- 代码与复现：[LMCache](https://github.com/LMCache/LMCache)；[官方 blending 文档](https://github.com/LMCache/LMCache/blob/dev/docs/source/kv_cache_optimizations/blending.rst)，注意该文档为旧 in-process 模式，按版本锁定。
- 与本课题关系：提供选择性重算及 I/O overlap 技术基础；不同上下文近似修复不是同一上下文物理缺失修复。

### [06] Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot

- 发表：2025 · FAST；[来源](https://www.usenix.org/conference/fast25/presentation/qin)。
- 阅读与核验：A：官方摘要；官方开源文档。
- 问题与方法：P/D 分离，CPU/DRAM/SSD/NIC 形成共享 KV Pool，缓存感知调度及 SLO 准入。
- 已报告发现：真实 trace 下在所设 SLO 中有效请求容量增加 59%–498%；不是单机性能保证。
- 模型/数据/基准/指标：真实生产 trace；论文的具体模型/硬件需正文核验；有效请求容量、TTFT/TBT SLO。
- 代码与复现：[Mooncake](https://github.com/kvcache-ai/Mooncake)，[官方文档及 traces](https://kvcache-ai.github.io/Mooncake/index.html)，Store/Transfer Engine 已开源，不等于全部生产调度器。
- 与本课题关系：现实基线与工作负载来源。应允许热点复制、共享、合并 GET、路由优化，不能故意禁用。

### [07] LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference

- 发表：2025 · arXiv 预印本（本轮不宣称正式会议）；[来源](https://arxiv.org/abs/2510.09665)。
- 阅读与核验：B：作者摘要；C：官方仓库。
- 问题与方法：多层 KV 共享、offload、批量移动、控制 API、流水化，跨引擎/请求。
- 已报告发现：首版摘要报告与 vLLM 结合在多种负载中吞吐最多 15×；版本和评估配置需核实。
- 模型/数据/基准/指标：多种企业级推理负载；具体模型/Benchmark 未核实；吞吐与 KV 移动性能。
- 代码与复现：[LMCache](https://github.com/LMCache/LMCache) 公开；须记录确切 commit、connector/API 版本。
- 与本课题关系：两课题的实际外部缓存集成基础；先做不改模型的正常路径基线。

### [08] CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving

- 发表：2024 · SIGCOMM；[来源](https://doi.org/10.1145/3651890.3672274)。
- 阅读与核验：A：正式摘要、[作者研究页](https://www.microsoft.com/en-us/research/publication/cachegen-fast-context-loading-for-language-model-applications-via-kv-cache-streaming/)。
- 问题与方法：张量压缩与自适应传输，带宽变差时调整压缩或重算部分 KV。
- 已报告发现：4 个 LLM、4 数据集共 662 contexts；KV 缩小 3.5–4.3×、上下文获取与处理延迟缩短 3.2–3.7×；质量影响很小（原报告）。
- 模型/数据/基准/指标：具体模型/数据集组合未全文核实；延迟、存储字节、准确率/困惑度。
- 代码与复现：[作者公开代码](https://github.com/UChi-JCL/CacheGen)。
- 与本课题关系：A 的强替代手段；压缩+读取/重算不是新思想；同表示对照才能公平。

### [09] Bidaw: Enhancing Key-Value Caching for Interactive LLM Serving via Bidirectional Computation–Storage Awareness

- 发表：2026 · FAST；[来源](https://www.usenix.org/conference/fast26/presentation/hu-shipeng)。
- 阅读与核验：A：正式摘要。
- 问题与方法：按存储层与 KV 大小调度请求；利用响应预测未来访问，选择性保存存储效率高的历史状态。
- 已报告发现：原摘要：响应延迟最多降低 3.58×，吞吐提升最多 1.83×。
- 模型/数据/基准/指标：作者交互会话负载及公开多轮会话负载；具体模型及硬件待全文核实。
- 代码与复现：本轮未核验官方仓库；官方论文页。
- 与本课题关系：说明计算/存储双向调度和成本感知缓存不是新概念；A/B 都要排除简单打分。

### [10] SYMPHONY: Enabling Compute-Memory Disaggregation in LLM Serving Systems

- 发表：2026 · NSDI；[来源](https://www.usenix.org/conference/nsdi26/presentation/agarwal)。
- 阅读与核验：A：正式摘要。
- 问题与方法：advisory prefetch hints、优先级与协同 GPU/存储管理，实现请求级负载均衡。
- 已报告发现：摘要验证能在延迟约束下解耦计算与缓存；本轮未核实定量结果。
- 模型/数据/基准/指标：chatbot/agent 多轮负载；模型、规模、基线细节待正文；延迟与扩展性。
- 代码与复现：本轮未核验官方代码。
- 与本课题关系：A 的生产级调度竞争；B 需区分请求优先级和重算集合价值。

### [11] KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows

- 发表：2025 · NeurIPS；[来源](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b7971d31a7d5eb0f1eed2f8f6f368195-Abstract-Conference.html)。
- 阅读与核验：A：正式摘要及仓库。
- 问题与方法：Agent Step Graph、steps-to-execution、节点级淘汰、预取及共享前缀管理。
- 已报告发现：对 SGLang hierarchical radix cache，单 workflow 最多 1.83×、多并发 workflow 最多 2.19× 加速。
- 模型/数据/基准/指标：Agent workflow 及长提示、多并发；具体模型/benchmark 待全文复核。
- 代码与复现：[官方 KVFlow](https://github.com/PanZaifeng/KVFlow)。
- 与本课题关系：共享度和未来访问预测属于已有思想；A/B 使用工作流热度作为对照而非创新。

### [12] Efficient Memory Management for Large Language Model Serving with PagedAttention

- 发表：2023 · SOSP；[来源](https://doi.org/10.1145/3600006.3613165)。
- 阅读与核验：A：正式摘要。
- 问题与方法：分页 KV、请求内外共享、降低碎片与重复。
- 已报告发现：相同延迟下吞吐 2–4×（原评估）。
- 模型/数据/基准/指标：多种 LLM、生成算法；具体 trace 未核实；吞吐与延迟。
- 代码与复现：[vLLM](https://github.com/vllm-project/vllm)。
- 与本课题关系：两课题使用实际页布局；逻辑 Token block 与编码 symbol 不可混为一谈。

### [13] SGLang: Efficient Execution of Structured Language Model Programs

- 发表：2024 · NeurIPS；[来源](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html)。
- 阅读与核验：A：正式摘要。
- 问题与方法：RadixAttention、结构化程序 runtime、跨调用共享 prefix。
- 已报告发现：原评估多任务最多 6.4× 吞吐提升。
- 模型/数据/基准/指标：agent control、reasoning、few-shot、JSON、RAG、多轮 chat；模型具体组合待核实。
- 代码与复现：[SGLang](https://github.com/sgl-project/sglang)。
- 与本课题关系：Prefix 树、共享对象与淘汰的基线；共享 KV 不重复计费。

### [14] C2DN: How to Harness Erasure Codes at the Edge for Efficient Content Delivery

- 发表：2022 · NSDI；[来源](https://www.usenix.org/conference/nsdi22/presentation/yang-juncheng)。
- 阅读与核验：A：官方摘要。
- 问题与方法：CDN 混合复制/编码，用 parity 布局平衡写流量、降低失效 miss spike。
- 已报告发现：相比复制 CDN，byte miss ratio 低 11%、写负载不均降低 99%，作者报告消除节点不可用引起的 miss spike。
- 模型/数据/基准/指标：2000+ CDN 集群月级日志及原型；非 LLM；byte miss、可用性、write load。
- 代码与复现：官方论文页；本轮未确认独立代码。
- 与本课题关系：证明编码缓存布局优化、冷热混合保护已有研究。

### [15] COAR: Computation-Aware Erasure-Coded Repair in Storage Clusters for Distributed Data Analytics

- 发表：2026 · ICDCS；[来源](https://stlab.wnlo.hust.edu.cn/nr.jsp?urltype=news.NewsContentUrl&wbnewsid=2040&wbtreeid=1046)。
- 阅读与核验：A：作者实验室报告 + [作者书目](https://yuchonghu.com/publications.html)；全文未读。
- 问题与方法：联合上传/下载带宽与解码计算能力调度修复，复用多块修复中间数据。
- 已报告发现：作者报告单块/多块/整节点修复时间最多降低 59.80%/58.07%/59.47%。
- 模型/数据/基准/指标：Alibaba Cloud，Hadoop 3.0.0、Spark 2.4.0、HiBench K-means/OLAP/PageRank；修复时间。
- 代码与复现：[合作者出版列表](https://www.cse.cuhk.edu.hk/~pclee/www/pubs.html) 提供 PDF 链接；官方代码未确认。
- 与本课题关系：计算感知编码修复已存在，区别应是模型原生选择性重算及非可加的恢复需求，而非仅编码解码资源。

### [16] CacheSlide: Unlocking Cross Position-Aware KV Cache Reuse for Accelerating LLM Serving

- 发表：2026 · FAST；[来源](https://www.usenix.org/conference/fast26/presentation/liu-yang)。
- 阅读与核验：A：官方摘要。
- 问题与方法：相对位置一致的跨位置复用，位置编码和加权校正 Attention，少量 Token 计算及分层 spill。
- 已报告发现：原摘要：延迟降低 3.11–4.3×、吞吐 3.5–5.8×。
- 模型/数据/基准/指标：多 LLM、Agent benchmark；具体模型及任务细节待正文。
- 代码与复现：基于 vLLM；本轮未确认独立仓库。
- 与本课题关系：不能把非连续复用本身称为创新；位置改变与原上下文缺失需分开。

### [17] Multi-tier dynamic storage of KV cache for LLM inference under resource-constrained conditions

- 发表：2026 · Complex & Intelligent Systems（期刊 DOI）；[来源](https://doi.org/10.1007/s40747-025-02200-4)。
- 阅读与核验：A：出版者 HTML 中策略模块及 Fig.14 描述；年份以出版页最终核对。
- 问题与方法：多层 KV 存储，按匹配率和估算加载/重算耗时选择全加载、部分前缀加载或重算。
- 已报告发现：Fig.14 的作者结论为选择性策略在不同匹配率下 TTFT 优于固定复用/重算；具体数值未取。
- 模型/数据/基准/指标：LLaMA2-7B，batch 50，1K 输入；改变匹配率；TTFT。
- 代码与复现：本轮未核实仓库。
- 与本课题关系：A 的无编码成本选择基线；简单 load-vs-compute 策略已存在。

### [18] ReKV: Overlapping Quantized KV Transfer and Suffix Recomputation

- 发表：2026 · arXiv 预印本；[来源](https://arxiv.org/abs/2611.08770)。
- 阅读与核验：B：检索返回作者论文摘要（镜像）；未核验正式发表。
- 问题与方法：P/D 交接中传量化前层 KV 和 BF16 边界 hidden state，重算后层，与传输重叠。
- 已报告发现：摘要报告 Q8 在跨节点 H100 模型形状合成 8K 实验交接加速 2.36–3.65×；另有真实权重 BF16 实验 1.16–1.63×。不要混淆。
- 模型/数据/基准/指标：Qwen2.5-7B/3B、Qwen3-8B；合成 handoff 与 real-weight 分开；handoff latency、质量。
- 代码与复现：官方代码未核实；后续取得原文。
- 与本课题关系：A 的通信/计算替代与 B 的 hidden-state checkpoint 强反例；不能把 layer 重算独立当新。

### [19] When Fancy Eviction Fails: Rethinking Cache Replacement For LLM Prefix Reuse

- 发表：2026 · arXiv 预印本；[来源](https://arxiv.org/abs/2609.28870)。
- 阅读与核验：B：作者摘要。
- 问题与方法：真实 trace 对比 14 种淘汰算法；recency 很强，miss 代价有异质性；提出计算节省率、oracle 和 partial eviction。
- 已报告发现：报告复杂算法相对 LRU 的收益有限；未提取量化数值，非 EC 结果。
- 模型/数据/基准/指标：两家公司生产 traces、HBM/大内存池；compute-savings、cache miss。
- 代码与复现：摘要称将发布 trace/simulator；本轮未核实发布状态。
- 与本课题关系：A/B 必须有 LRU 与代价感知淘汰、避免将重算异质性称为全新发现。

### [20] DéjàVu: KV-cache Streaming for Fast, Fault-tolerant Generative LLM Serving

- 发表：2024 · ICML；[来源](https://proceedings.mlr.press/v235/strati24a.html)。
- 阅读与核验：A：正式摘要。
- 问题与方法：KV 流式库支持 prompt-token 分离、microbatch swapping 与状态复制容错。
- 已报告发现：摘要报告多模型及云环境有效；未核实具体倍数。
- 模型/数据/基准/指标：多个大模型、pipeline parallel、云部署；恢复延迟、资源利用率。
- 代码与复现：本轮未确认官方独立 artifact。
- 与本课题关系：B 的复制/保护强基线；A 的状态流式传输背景。

### [21] DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving

- 发表：2024 · OSDI；[来源](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)。
- 阅读与核验：A：正式摘要。
- 问题与方法：P/D 阶段独立配置与部署，优化联合 TTFT/TPOT goodput。
- 已报告发现：原报告可服务 7.4× 更多请求或 12.6× 更紧 SLO，超过 90% 请求满足限制。
- 模型/数据/基准/指标：多 LLM/应用/SLO；具体模型与 trace 待正文；goodput。
- 代码与复现：官方论文页；本轮未核实独立代码。
- 与本课题关系：A 的系统级度量；局部 TTFT 改善不代表整体 goodput。


## 3. 工程证据：独立于正式论文计数

1. **Generalized KV Cache Reuse**，vLLM RFC #25950（2025-09-30）。[正文与评论](https://github.com/vllm-project/vllm/issues/25950)。提出非连续有效 KV 的复用、Query-Hole、原位置 mask 和 Token×Layer 细化。2026-01-12 评论报告借助辅助请求实现 hole recompute（可能重复 HBM→SRAM 读取）；2026-05-16 stale 自动关闭。不是已合入的通用接口。
2. **Holemiss**，vLLM RFC #65172（2026-11-02；2026-12-07 更新）。[RFC](https://github.com/vllm-project/vllm/issues/65172)；[Ascend 伴随 RFC](https://github.com/vllm-project/vllm-ascend/issues/20692)；[CUDA 实验 PR](https://github.com/vllm-project/vllm/pull/70627)；[研究原型固定提交](https://github.com/valvarl/vllm/tree/20d65ec712faee98f6755bc840605ad285c73085/rfc-artifacts/holemiss-v1)。开发者报告：Qwen3-32B/Ascend 910C TP2，65,536 Token 中缺失 128 Token layer-addressable 对象，64 个 greedy 输出 Token 与 no-cache 参考一致；128K TP8 敏感性实验受影响 TTFT 中位数 19.83→2.55s，每策略 5 个受影响样本，全部 58 offered 请求联合 SLO 22→57 个；B300 并发 128 rare miss 下 p95 TTFT 1.70→1.41→1.32s（suffix/repair/repair batching），每值三次运行各自 p95 的中位数、每运行 62 受影响请求；整体 throughput ±2%。这些是上一轮直接查询 GitHub 的开发者数据，本轮重查 RFC 确认该技术仍为公开研究方案；不是独立复现，不可推广到 4090/A100、任意 disjoint hole、任意 connector，也不保证 bitwise KV。
3. **实现状态**：[#68139](https://github.com/vllm-project/vllm/pull/68139) 报告接口、[#68140](https://github.com/vllm-project/vllm/pull/68140) 调度生命周期、[#68377](https://github.com/vllm-project/vllm/pull/68377) worker、[#71827](https://github.com/vllm-project/vllm/pull/71827) 多区域、[#7012 LMCache](https://github.com/LMCache/LMCache/pull/7012) coverage，最新 RFC 快照仍描述 open/draft、qualified 组合有限；不声称各 PR 独立核对合并状态。下一阶段在 pinned research commit 上复现，先支持单连续洞、标准全注意力、TP1；无法移植则独立 HF 原型，不用 stable vLLM 默认支持来假定可行。
4. **vLLM APC 官方文档**：[Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) 明确 longest contiguous full-block prefix；block hash 覆盖之前 Token，模型/adapter/position/cache format 必须一致。官方 [Mooncake connector/store 指南](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/deployment/integrations/vllm/kv-cache-storage.md) 已支持共享外存，本文不假定生产已有 noncontiguous repair。
5. **数值一致性**：[Thinking Machines Lab 2025](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) 与 [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) 提醒 batch/归约/计算路径变化可破坏逐位一致。EC 仅处理同版本已验证原始字节；replay 新值标记为新的物理版本，不得用于旧 parity 或不经审核写回跨请求共享缓存。
6. **真实负载**：[vLLM × Mooncake 2026-05-06](https://vllm.ai/blog/2026-05-06-mooncake-store) 提供 610 个 Codex/SWE-bench Pro traces 的分析及数据入口，报告跨轮上下文增长/复用；[Mooncake 官方 trace 入口](https://kvcache-ai.github.io/Mooncake/index.html)。这些 trace 不自动提供节点拥塞、故障率、真实 KV 张量或完整 Token，不能拿长度/哈希当文本做质量验证；检查字段、时间单位、block size、许可、版本及 hash 语义。

## 4. 最近邻工作逐项对比

| 最近邻 | 问题/假设 | 技术机制/应用场景 | 验证与贡献 | 对本项目的否决性区别 |
|---|---|---|---|---|
| ECPrefix (DAC'26) | 热点副本有限导致负载不均 | 编码热点 prefix，对象 profile、自适应条带、流水读取 | 摘要报告 TTFT 最多下降 52.3% | 必须核实是否已经允许部分 KV 保留和主动重算；若有，进一步收窄到 rank-constrained 读取/重算集合；仍无差异则报告不足 |
| EC-Cache (OSDI'16) | any-k 完整对象读取减少慢节点 | late binding；通用对象缓存 | 同内存下平衡和尾部读延迟改善 | 新对象不要求从编码域完全恢复，只需用精确 KV 与 replay 得到有效状态；但需要真实 GPU 替代收益 |
| Cake (ICML'25) | 前部计算较便宜，I/O 与 compute 并行 | 双向交会及调度，输入 prefix | §4/5.1/5.7，平均 TTFT 2.6× | 简单 read/compute balance 不是贡献；非连续、编码可识别子集及 rank 约束才可能构成差异。必须比较同样优化的 Cake-like + EC |
| Holemiss (RFC 2026) | 已读到的 suffix 合法，缺失局部可 replay | 可信边界、授权写入、修复 verdict | 公开 Ascend/B300 研究验证 | 其主场景 exceptional load loss；本项目主动停止/跳过慢 GET，动态选择精确部分和重算集合；复用安全不能减弱 |
| GhostServe (MLSys'26) | TP 机内 GPU 故障，checkpoint/recompute 代价 | 前部重算、其余 chunk EC | 8 H200 等，故障场景 | EC+recompute 已有；这里是正常外存读与非连续查询，独立字节版本，不能宣称混合恢复首次 |


## 5. 研究空白、反证与基线决策

**已解决/高风险重叠：** parity 正常读、自适应 stripe、流水读、选择性复制、计算与加载并行、简单 load/recompute 阈值、普通跨资源调度。**待验证的差异：** 系统码在只取得部分分片时能否按时获取满足因果依赖的精确原始 KV 子集，且通过可预算的 replay 补齐剩余，改变最佳读取计划及真实系统 p95/p99 goodput。MDS k 阈值不能用重算新值冒充原始已知符号来突破；详见 IDEAS.md。

核心基线 5 种：① ECPrefix（全文复核前仅可标 ECPrefix-inspired，不用论文数字代替测量）；② EC-Cache any-k（含 hedging/cancel/排队）；③ Cake-like 并行计算/加载及主动 non-contiguous replay（同等优化）；④ Holemiss-like 无 EC，含正常主动 skip 扩展；⑤ ECPrefix-inspired + Holemiss/Cake 的简单拼接（同预算并行、可调优）。Mooncake 选择性副本/合并 GET、普通直接读取、全量/后缀 replay 是额外必要对照；Oracle 仅为上界。它们的结果与实现可用性详见上表；尚无统一可比 benchmark。

创新风险高：ECPrefix 正文未获取、Cake 已对位置重算规律建模、COAR 已考虑网络及解码算力，禁止以资源感知作为唯一贡献。若最佳固定码+贪心调度与 oracle 接近，或者真实长尾主要为共享 NIC 饱和导致发 parity 更拥塞，应保留项目但停止复杂方法开发，记录负面结果。审稿人最可能质疑“为何不用副本/Cake”“人为注入慢节点”“小规模仿真能否代表生产”；必须有真实 trace、校准 profile、相同资源、端到端实测。

## 6. 阅读与复现待办

1. 获取 ECPrefix 正文/附录及作者 artifact，记录出版页、具体 code/layout、条带/读取与重算边界、硬件、模型及 traces。DOI `10.1145/3770743.3804204` 在本轮访问失败，不作为全文证据。
2. 固定 Holemiss 研究提交，检查 connector attestation、CUDA 实验代码及依赖；不得假定主线稳定。逐篇核查直接竞争论文全文、正式版本、模型和指标，联系作者或复刻未开源基线。
3. 使用相同工作负载、相同 KV representation、相同总缓存字节/故障域与 GPU 预算重新测量；原论文的不同规模数字不能拼成排行榜。
4. 每次获得新文献，注明日期、原文位置和可能否定本课题的证据，更新 LOG.md。

## Phase 2 复核 — 2026-12-09

实际检索窗口为 2025-12-09 至 2026-12-09，涵盖 ACM/DAC、USENIX、PMLR、GitHub、arXiv、作者机构和数据发布页。按方法相关性保留 EC-Cache、Cake 和 Mooncake 等早期工作。

- **ECPrefix** 已核验 DOI 10.1145/3770743.3804204、DAC 编号 576。ACM PDF、download=true、EPDF 和全文入口实际返回 HTTP 403。OpenAlex 将出版者 PDF 索引为 OA、未列仓储副本。会务和作者页面未找到可核验全文，GitHub 名称检索无结果。热点对象、Adaptive Striping 与 Pipelined Reading 只有公开机制级信息；条带选择、流水粒度、负载反馈和原论文实验配置均待核查。 [ACM](https://doi.org/10.1145/3770743.3804204) · [DAC](https://63dac.conference-program.com/presentation/?id=RESEARCH1632&sess=sess140) · [作者机构](https://storage.hust.edu.cn/info/1014/2001.htm) · [OA 索引](https://api.openalex.org/works/https://doi.org/10.1145/3770743.3804204)
- **EC-Cache** 正文 §5–6。Alluxio 原型以 ISA-L 对对象在线进行 RS 编码，late binding 并行发出 k+Δ 个读取，等待最早完成的 k 个。论文多数实验使用 55 台 EC2，25 台后端每台 8 GB、30 台压测实例，VPC 实测约 4–5 Gbps。Phase 2 单机 TCP 代理覆盖读取机制。 [USENIX 正文](https://files.usenix.org/s3fs-public/cdn/osdi16-rashmi.pdf)
- **Holemiss** 作者材料归档已下载，三份补丁以 db9527a4 为基底按顺序通过 git apply --check 并应用。归档有 sampleless fallback、scheduler 生命周期、worker replay，缺 Ascend/Mooncake 补丁。固定 CUDA 依赖为 Torch 2.13.0 与 Transformers 5.10.4–5.17.x。现有证据未建立通用多区间、逐层 Slot 写回、异步调度、TP 和投机解码兼容性。 [补丁归档](https://github.com/valvarl/vllm/tree/20d65ec712faee98f6755bc840605ad285c73085/rfc-artifacts/holemiss-v1)
  - #25950 于 2026-05-16 自动关闭，#65172 截至 2026-12-09 Open。 [#25950](https://github.com/vllm-project/vllm/issues/25950) · [#65172](https://github.com/vllm-project/vllm/issues/65172)
  - #68377 Open、未合并，头 2611ddf4af0a00a1783c84fb04647fdf015a77dc。实现 eager worker 原生 replay、层边界和调度器授权。 [#68377](https://github.com/vllm-project/vllm/pull/68377)
  - #70627 Draft、未合并，头 5c77adf25cc55c8f6a5fb081dc13b753dcaee47c。适用 TP1/PP1、全深度 attention-only repair batching。 [#70627](https://github.com/vllm-project/vllm/pull/70627)
  - #71827 Open、未合并，头 338f6507c875535a550ead15dcb5824a6fac3b7f。依赖多区域排序及 transfer generation 的 connector coverage，LMCache coverage #7012 也处于 Draft。 [#71827](https://github.com/vllm-project/vllm/pull/71827) · [LMCache #7012](https://github.com/LMCache/LMCache/pull/7012)
- **PriorityFEC**，2026 年 11 月 v4。边缘 Agent handoff 在带宽、丢包和截止时间约束下，通过流式 FEC 与 DQN 选择原始/修复传输。KV 编码与期限联合分配已有先例。需分别核对同上下文正常 prefix 对象读取与原生 hole replay 的具体贡献。 [作者正文](https://arxiv.org/html/2610.21390v4)
- **RISK-KV**，2026 年 10 月。跨层双侧 anchor 与 ridge regression 重建请求迁移后的 KV，并以 ΔNLL 约束质量。选择性恢复加质量门禁已有直接先例，其误差机制来自跨层预测。 [作者正文](https://arxiv.org/html/2610.29544v1)
- **ReKV**，2026 年 11 月。量化 KV 传输与连续层后缀重算重叠，发送 BF16 边界 hidden state。计算和传输重叠已有先例。另一个同名 IEEE 跨精度切换工作应分开引用。 [作者正文](https://arxiv.org/html/2611.08770)
- **CacheSched**，ATC 2026。集群路由与 worker 批处理依据 GPU 执行窗口约束 host 预取，覆盖分层 KV 的通信和推理调度。 [作者 PDF](https://kyleshu.github.io/assets/pdf/atc26_CacheSched_paper.pdf)
- **KVC-TierSim**，HotStorage 2026 artifact，作为离散事件模拟分层缓存与 TTFT/SLO 成本的参考。 [作者仓库](https://github.com/sbu-fsl/KVC-TierSim)
- 在已核验全文及 PR 中未确认有完全重合的正常读路径。ECPrefix 全文仍是主要证据缺口。GhostServe 保留为 TP 故障 checkpoint 和恢复对照，端到端比较须对齐其 8 卡故障场景。 [GhostServe 作者正文](https://arxiv.org/html/2605.00831v1)

## Phase 2.5 复核 — 2026-12-09

| 直接邻近工作 | 核验要点与本项目边界 |
|---|---|
| EC-Cache、ECPrefix | EC-Cache 的对象级编码、late binding 与同预算复制是必须对比的经典机制。ECPrefix 会议与机构资料只公开机制级描述。本轮再次检查会议材料、作者书目与公开 GitHub 名称搜索，未发现全文镜像或 artifact。ACM 落地页返回 403。原法复现保持 BLOCKED。 [EC-Cache 正文](https://files.usenix.org/s3fs-public/cdn/osdi16-rashmi.pdf) · [DAC](https://doi.org/10.1145/3770743.3804204) · [作者机构](https://storage.hust.edu.cn/info/1014/2001.htm) |
| Cake、CacheBlend | 前者从前向计算、反向加载并竞争会合，后者处理重新组合文本造成的上下文变化。本项目只复用同原始上下文下未受污染的 KV，比较使用实际 I/O 与正常的后缀重算。 [Cake](https://proceedings.mlr.press/v267/jin25d.html) · [CacheBlend](https://arxiv.org/abs/2405.16444) |
| SAFE-KV，AACL Findings 2026 | 非前缀 RAG 组合会引入后续 KV 因果污染。论文对同题全文 Prefill 验证，并展示高保真后缀修复的成本。它建立因果合法性与最低成本回退的强约束；本文的中间缺失仍来自同一次正确的原始计算。 [ACL Anthology](https://aclanthology.org/2026.findings-aacl.155/) |
| Holemiss、Mooncake、GhostServe | 2026-12-09 再查 #68377 Open、#70627 Draft、#71827 Open，均未合并，头提交分别为 2611ddf、5c77adf、338f650。未找到能在当前 PyTorch 2.7/Transformers 4.57 CUDA 栈直接运行参考补丁的证据。Mooncake 的生产层次和 GhostServe 的故障恢复不能由本地读代理替代。 [Holemiss RFC](https://github.com/vllm-project/vllm/issues/65172) · [Mooncake](https://github.com/kvcache-ai/Mooncake) · [GhostServe](https://arxiv.org/abs/2605.00831) |
| Thinking Machines、LLM-42 | 已有 batch invariance 同配置内对照和 decode–verify–rollback。LLM-42 正文讨论 Prefill/Decode 使用不同归约策略的限制。本文必须量化无缓存、匹配缓存 Decode 和选择性重算之间的独立差异。 [Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) · [LLM-42 正文](https://arxiv.org/html/2601.17768v2) |
| Vosti、CoRun、BlockLock | Vosti 将确定性扩展到 batch、分块、Prefill/Decode 和 KV 复用，说明 batch-invariant 模式未必覆盖跨阶段误差。CoRun 隔离 Prefill 并固定 Decode 形状。BlockLock 采用固定几何，已公开 Qwen3-14B 和 A100 相关证据。描述性误差或相同形状控制本身不足以立项，潜在差异在同上下文、原位部分丢失恢复的合法性和成本。 [Vosti](https://arxiv.org/html/2609.38981) · [CoRun](https://arxiv.org/abs/2608.14376) · [BlockLock](https://arxiv.org/html/2611.06977) |
| vLLM Batch Invariance | 官方页给出 NVIDIA CC≥8.0，A100 满足硬件范围。已列 Qwen3-1.7B/4B/8B，当前页列举的测试型号未明确涵盖 Qwen3-14B 或 Holemiss 回放。功能支持与 KV 位级等价应分别验证。 [vLLM Batch Invariance](https://docs.vllm.ai/en/stable/features/batch_invariance/) |
| Vidur | 算子级实测输入运行时 lookup，再由分层调度器驱动离散事件。在 CodedKV 中需要独立校准 persistent TCP、CPU 完整性、GPU 的恢复形状及队列。 [Vidur 正文](https://arxiv.org/html/2405.05465) |
| PriorityFEC、RISK-KV、CacheSched、ReKV | 分别覆盖有截止时间的 KV-FEC、带质量约束的跨层修复、缓存 I/O 调度、量化传输与后缀重算。若要提出原课题贡献，仍需同时证明真实等预算收益、部分失败时的路径互补性和区别于这些工作的调度机制。 [PriorityFEC](https://arxiv.org/html/2610.21390v4) · [RISK-KV](https://arxiv.org/html/2610.29544v1) · [CacheSched](https://kyleshu.github.io/assets/pdf/atc26_CacheSched_paper.pdf) · [ReKV](https://arxiv.org/html/2611.08770) |

## Phase 3A 文献复核（2026-12-09）

| 来源 | 与本研究的关系 |
|---|---|
| EC-Cache、Tail at Scale、Mooncake | 任意分片分派、hedge 与 tied cancellation、KV 迁移和热点容量均是必要对照。A 的问题是恢复计算尚未进入 GPU 时，能否用合法数据更新执行方式。 [EC-Cache](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/rashmi) · [Tail at Scale](https://research.google/pubs/the-tail-at-scale/) · [Mooncake](https://github.com/kvcache-ai/Mooncake) |
| ECPrefix、COAR、GhostServe | DAC 摘要与作者机构确认 ECPrefix 的热点对象、自适应条带和流水线；未获得能重现具体算法的正文、配置或 artifact。DOI 返回 HTTP 403，会务检索版只见摘要，作者机构与个人书目未提供可核验全文或代码，维持 BLOCKED。COAR 研究带计算成本的存储修复，GhostServe 研究 GPU 故障恢复；可借用资源建模方法，实验故障面不同。 [DAC](https://63dac.conference-program.com/presentation/?id=RESEARCH1632&sess=sess140) · [作者实验室](https://stlab.wnlo.hust.edu.cn/nr.jsp?urltype=news.NewsContentUrl&wbnewsid=2026&wbtreeid=1046) · [作者书目](https://yuchonghu.com/publications.html) · [GhostServe](https://arxiv.org/abs/2605.00831) |
| Holemiss / Generalized KV Reuse | GitHub API 核验 #25950 Closed、#65172 Open；#68377、#71827 Open，#70627 Open/Draft，均未合并，头 SHA 分别 2611ddf4、338f6507、5c77adf2。已保留作者归档 20d65ec 与可应用补丁；Phase 2.5 锁定依赖与现有 CUDA Torch 2.7 / Transformers 4.57 环境不兼容，CUDA 仍未跑通。 [RFC 65172](https://github.com/vllm-project/vllm/issues/65172) · [RFC 25950](https://github.com/vllm-project/vllm/issues/25950) · [作者补丁](https://github.com/valvarl/vllm/tree/20d65ec712faee98f6755bc840605ad285c73085/rfc-artifacts/holemiss-v1) |
| AsymCache、FlashInfer、PagedAttention、Sarathi | AsymCache 已把非连续历史、位置感知重算与调度连在一起，对 C 创新性影响最大。FlashInfer 已有成熟分页、Ragged 和 Cascade 机制。Sarathi 的 chunked prefills 是混合批处理必比参考，Llumnix 提供迁移/调度背景。 [AsymCache](https://arxiv.org/abs/2606.02964) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [Sarathi](https://github.com/microsoft/sarathi-serve) · [Llumnix](https://github.com/AlibabaPAI/llumnix) |
| Cake、CacheBlend、CacheWeave、CachedAttention | Cake 是计算/I/O 重叠强基线。CachedAttention 更直接覆盖分层预取；CacheBlend/CacheWeave 探索位置无关上下文复用，允许重建部分状态，本项目当前使用同上下文精确身份和所有因果依赖。 [Cake](https://proceedings.mlr.press/v267/jin25d.html) · [CacheBlend](https://arxiv.org/abs/2405.16444) · [CacheWeave](https://arxiv.org/abs/2611.01735) · [CachedAttention](https://www.usenix.org/conference/atc24/presentation/gao-bin) |
| CacheRoute | 规划热点前缀的 affinity 与放置能更改实际命中与负载。共享 Prefix 的系统验证必须考虑路由歪斜，不能直接从 Trace 哈希候选推断请求会并行。 [CacheRoute](https://arxiv.org/abs/2608.19677) |
| Thinking Machines、LLM-42、Vosti、BlockLock | 与批依赖和固定几何、缓存可移植性、归约一致性高度相关；填充本身已缺乏创新性。下一证据缺口是缺失位置变化是否产生可预测且有部署意义的额外误差。 [Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) · [LLM-42](https://github.com/microsoft/llm-42) · [Vosti](https://arxiv.org/abs/2609.38981) · [BlockLock](https://arxiv.org/abs/2611.06977) |
| Vidur | 实测标定的评估参考。Phase 2.5 simulator 排序弱，本轮不以仿真估计声称系统收益。 [Vidur](https://github.com/microsoft/vidur) |

### Phase 3A 补查（2026-12-09）

- **延迟绑定与异步读取。** TokenSpeed 的异步 L3 读取有软等待时限、验证通过后等待 GPU admission 的 Host 缓冲、持有额度和传输完成确认。调度器处理超时或撤销后才处理完成事件，以阻止已分离的读取发布结果。2026 年 11 月的 KVSP 个人 Internet-Draft §6.5 也描述了带租约和摘要验证的分块预取，预取到期后用已载入前缀并重算剩余部分。A 的待验证差异是允许合法迟到数据在 GPU 执行前改变已排队的恢复计划，并分别测量原始块和 Parity 的增量收益。 [TokenSpeed 异步 L3 设计](https://lightseek.org/tokenspeed/design/async-l3-cache) · [KVSP Internet-Draft §6.5](https://datatracker.ietf.org/doc/draft-li-kvcache-efficient-storage/#section-6.5)
- **渐进式加载与重算。** CacheFlow 2026 年 9 月 v2 以批次级动态规划在 Token × Layer Block 网格上选择阶梯形重算边界，用保存的边界激活支持多 GPU 分段独立恢复，并在 A100/H100 上与 Cake 等方法比较。其模型在每层计算连续前缀并加载剩余 KV，论文称录用后公开代码。DroidSpeak（NSDI 2026）以保存的边界激活为输入，在跨模型近似复用中流水执行分层重算与 KV 加载。HCache（EuroSys 2025）将实际中间激活、KV 加载和 Token 重算按层组织。B 的新证据需要来自同一上下文的非连续缺失、按需消费与合法的编码恢复，并对齐无编码渐进式基线的粒度、激活存储预算和 I/O。 [CacheFlow v2 §§3–4](https://arxiv.org/html/2604.25080v2) · [DroidSpeak，图 8–9](https://www.usenix.org/system/files/nsdi26-liu-yuhan.pdf#page=8) · [HCache §§4.1–4.2](https://chenyoumin1993.github.io/papers/eurosys25-hcache.pdf)
- **Holemiss 批处理与多区间。** NVIDIA 在仍为 Draft 的 #70627（头提交 `5c77adf`）报告 126 次接受的运行、504,000 个请求。实验为单 B300、Qwen2.5-3B BF16、FA4、8,192 输入/128 输出、TP1/PP1，用 CMX `EXISTS` 诊断注入屏蔽单个 128-token 对象。低故障频率、并发 128 时，受影响请求 P95 TTFT 的三次运行中位数为批量修复 1,318.0 ms、非批量修复 1,411.9 ms、后缀重算 1,700.7 ms。普通请求平均解码 ITL 分别为 18.86、18.18、17.85 ms，每次运行只有 62 个受影响请求，低故障频率的实际修复批量始终为 1，吞吐差异在约 ±2% 内。在全请求注入的并发 96/128 配置，非批量修复吞吐略高。作者另用重建连接器开展 GET 错误诊断，报告 150/150 目标 KV 逐字节一致和 50/50 输出序列一致。该诊断和正式吞吐测试使用不同连接器构建，均是开发者在 B300 的特定配置结果。本项目的 A100 CUDA 复现仍未完成。开放的 #71827 测试了按 Token 顺序修复多个合法区间，生产默认关闭多区间，仍拒绝该路径配合 `async_scheduling`。C 的匹配对照应同时报告受影响请求、普通请求及实际修复批量。 [批处理 PR #70627](https://github.com/vllm-project/vllm/pull/70627) · [多区间 PR #71827](https://github.com/vllm-project/vllm/pull/71827)
- **分块编码读取。** ECPipe（ATC 2017）已经分小块流水执行降级读取与修复，LESS（FAST 2026）用扩展 RS 子条带平衡修复读取字节和 I/O seek，并提供公开代码。D 要验证的是消费者执行顺序及重算替代能否节省读流量和尾延迟，同时计入子条带的校验、元数据和读取请求开销。 [ECPipe](https://www.usenix.org/conference/atc17/technical-sessions/presentation/li-runhui) · [LESS](https://www.usenix.org/conference/fast26/presentation/cheng) · [LESS artifact](https://github.com/keyuncheng/less)
- **Trace 回放。** Jia 等 2026 年 12 月 v2 预印本显示，在一个测试窗口中，整体缓存指标误差可低至 0.36% 以内，逐请求一致率仍为 91.13%–92.33%。其比较中 SGLang 客户端提交顺序与模拟器 admission 顺序有差异。验证共享前缀与 late binding 时，应保留逐请求缓存身份和实际接纳顺序，分别核对 offered requests 和已服务请求。 [What a KV-Cache Trace Must Preserve for Replay v2](https://arxiv.org/abs/2612.07778v2)

## Phase 3B 复核，2026-12-10

- AsymCache 的作者正式发布了主 artifact 和定制引擎。核了 README 和论文锁定的 vLLM `eb1f068d5fd78fb68a861a751caa5d9dc3e71904`（另有较新的分支 HEAD）。论文用 CUDA 12.8、H20，FA 子模块为 `699ab0c98e058f40ab46cc148c046bd8f356657e`，环境变量默认 arch 9.0，需独立完成 FA2/POD/c_set 三条构建链与 A100 ABI 验证。论文已覆盖非连续计算、位置相关重算代价、Cache residency 及针对 Decode 压力的自适应 chunk。这里可检验的差异在异步精确原片让已排队任务收缩，以及是否因此改变混批调度收益。 [论文](https://arxiv.org/html/2606.02964v1) · [作者 artifact](https://github.com/PKU-DAIR/AsymCache-Artifact) · [指定引擎提交](https://github.com/SpiritedAwayCN/AsymCache-Artifact-vLLM/tree/eb1f068d5fd78fb68a861a751caa5d9dc3e71904)
- Holemiss RFC 及 `#70627` 仍 open，后者为 draft，核对的 head 为 `5c77adf25cc55c8f6a5fb081dc13b753dcaee47c`。B300 的作者实验包括 batching、decode/prefill 共调度、CUDA graphs 和 CMX GET 失败。该论文竞争点与 SparseReplay 最接近，不能把混跑本身视为新颖。应对等比较“已公开强调度 + 同一次 admission 收缩”是否解释收益。 [RFC](https://github.com/vllm-project/vllm/issues/65172) · [PR](https://github.com/vllm-project/vllm/pull/70627)
- PatchKV 在编辑上下文后挑选固定稀疏重算集，并有 RoPE 修正；RelaxKV 选择重算 Query 后进一步近似缩小注意力历史。当前实现复用同一上下文、保留全部因果依赖，运行时以精确版本原片缩小重算集。Sieve 对已选稀疏 Attention 的 FP8 KV 做自适应晚物化，这种做法可启发 admission 元数据更新，尚非当前 BF16 项目的一对一基线。 [PatchKV](https://arxiv.org/abs/2609.26219) · [RelaxKV](https://arxiv.org/abs/2609.33503) · [Sieve](https://arxiv.org/abs/2612.11674)
- Massive Activations 表明少量激活 outlier 可有结构性作用。Shape-dependent 误差的解释仍需同样有效输入的本地 GEMM、相同 Q/K/V 和激活替换干预。BlockLock 同样测试特定几何下的一致性，需要明确部署合同。 [Massive Activations](https://arxiv.org/abs/2402.17762) · [BlockLock](https://arxiv.org/abs/2611.06977)
- AnchorKV 用稀疏 residual anchors 重建精确 KV，提供分层恢复区别之外的强对照。CacheFlow v2 已联合调节 token、层和设备。CodedKV 保留同上下文原片迟到和 RS 约束，需发现实际可区分的收益。 [AnchorKV](https://arxiv.org/abs/2611.00117) · [CacheFlow v2](https://arxiv.org/html/2604.25080v2)
- ECPrefix 的作者机构与 DAC 页面可读，已再查 DOI、作者及公开仓库。正文及官方代码仍未能核实；不按摘要推定实现。 [DAC 63 说明](https://63dac.conference-program.com/presentation/?id=RESEARCH1632&sess=sess140) · [作者机构](https://storage.hust.edu.cn/info/1014/2001.htm)

AsymCache 源码的 `vllm/attention/backends/flash_attn.py` 及 `vllm/core/scheduler.py` 可核对 POD 模式。服务器有 CUDA 12.8 编译器与 ninja，现有隔离环境为 Python 3.12 和 NVIDIA Torch 2.7 开发构建。作者构建配置固定 Python 3.10、不同 PyTorch wheel 与 H20，当前未对 A100 跑完独立安装和功能门禁。 [构建说明](https://github.com/PKU-DAIR/AsymCache-Artifact)

## Phase 3C 最接近研究对照

| 方向与工作 | 已有机制及证据 | 当前差异与否定风险 |
|---|---|---|
| ReplayStability — Numerical Instability and Chaos | 普通模型早层 avalanche、方向敏感性、跨架构及多精度 | 早层误差放大本身已有。必须区分旧 KV 与新轨迹混合的新增效应。 |
| ReplayStability — ME Layer | RMSNorm 与 FFN 参数共同产生巨大激活，残差传播与 Attention Sink 的干预 | 第 10 层 V 误差阈值不能直接当作新 ME Layer 发现，需比较激活位置和受控扰动。 |
| ReplayStability — LayerCast | BF16 存权重、FP32 计算，研究跨 batch/GPU 的数值重现 | 本地早层几何只有在同质量和性能预算下优于成熟精度/几何方案才有方法贡献。 |
| ReplayStability — Greedy precision invariance | 边界 Logit Margin、局部 FP32 head 和身体误差的适用面 | 大 KV 误差与输出一致不构成反例；更低 KV 误差也不保证输出。 |
| SparseReplay — AsymCache/Holemiss | 非连续 Attention、成本感知逐块淘汰、adaptive chunk 与混批 | 低 Query 平台可作为新的工作负载证据，成本感知本身已有。 |
| CodedKV — CacheFlow/EC-Cache | 边际恢复规划与编码读取替代路径 | 消除完整 Forward 的可恢复集合是否带来新增真实系统收益，仍需公平对照。 |

实际阅读了数值混沌的方法章节，论文把方向差分的极限与机器精度范围单独讨论。ME Layer 正文入口与摘要核对，尚未完成全文全部公式的独立审计。LayerCast 作者代码与论文已核对，后续需独立安装其实现。未把“未发现相同题目”当原创性证据。 [数值混沌](https://arxiv.org/html/2604.13206) · [ME Layer](https://proceedings.mlr.press/v306/shi26y.html) · [LayerCast](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f80094a824ba5912d4a2de169c404a40-Abstract-Conference.html) · [Greedy precision](https://arxiv.org/abs/2609.26621)


Phase 3C 补读 ME Layer 作者 HTML §3.1、§4.2 与 Appendix B。其研究用归一化权重高幅通道的能量份额、FFN 投影集中度和残差传播分析异常激活；WeMask 从 ME Layer 起改变 Attention 输入中的指定维度，目标是改善模型表示。这与保持原权重、Token 和 Attention 语义的回放一致性控制不同，不能直接借其消除通道作为本项目无损恢复方法。其 Qwen3-4B 案例聚焦首 Token；本项目目前是中洞 Query 的误差，不应把两者未经干预即等同。可借鉴按层观测与受控替换，但未完成作者代码的本地运行。 [作者全文 §§3–4](https://arxiv.org/html/2605.08504) · [作者代码](https://github.com/darkbluee77/ME_Layer)

本轮再次访问 ECPrefix DOI 与作者书目未取得全文，合法获取仍 BLOCKED；保留机制代理标签，不声称已超过原论文。


## 独立候选项目：SparseReplay

2026-12-10建立独立worktree，继承Phase3C归档9fa0a58。保留既有历史，不复用封存组调参，不创建新公开仓库。研究范围与决定性缺口见本目录PAPER_PLAN.md，当前并未放行正式投稿。共享模型通过运行参数引用，不复制权重。


## Phase 3D 实际复核（2026-12-11）

以下均核查原论文HTML、官方代码或RFC。预印本的结论按作者报告处理；没有读取的全文不推测细节。

| 工作与来源 | 本轮阅读/复用范围 | 对当前创新性的约束 |
|---|---|---|
| [AsymCache](https://arxiv.org/html/2606.02964v1)、[artifact](https://github.com/PKU-DAIR/AsymCache-Artifact) | §4.1–4.3、§5.1；固定vLLM与FA子模块，读取CTA分段和metadata代码并在sm80构建 | 非连续Q、位置成本、按边际延迟缓存管理及Adaptive Chunking已有覆盖；Graph或普通查表本身不足成文 |
| [Holemiss RFC](https://github.com/vllm-project/vllm/issues/65172)、[PR70627](https://github.com/vllm-project/vllm/pull/70627) | Draft head5c77adf；检查修复事务、混批、STORE提交顺序；作者B300结果不代表A100资格 | 恢复提交后持久化是可行生命周期，频率未知；不能把自行实现称官方Holemiss |
| [vLLM CUDA Graph](https://docs.vllm.ai/en/latest/design/cuda_graphs/) | full/piecewise分派与backend降级；当前文档与旧artifact版本分开 | 固定地址/形状捕获是成熟技术。本轮用于排除原型因素，不作为新贡献 |
| [CacheFlow v2](https://arxiv.org/html/2604.25080v2) | 依赖单调边界、批次DP、在线实测成本及未命中后缀约束 | Token×Layer恢复及批次边际规划已有强竞争；不得重复普通预取 |
| [Numerical Instability and Chaos](https://arxiv.org/html/2604.13206) | §IV早层有限精度放大、扰动尺度与方向对照 | 早层误差雪崩已知，有限差分与数学Jacobian不能混称 |
| [LayerCast官方代码](https://github.com/nanomaoli/llm_reproducibility/blob/main/evaluation/patch_layercast.py) | BF16权重存储、FP32线性计算、RoPE/cache适配源码；尚未完成本环境端到端比较 | 不能把局部FP32转换重新命名为新稳定机制；其参考实现另有版本适配成本 |
| [ME Layer](https://proceedings.mlr.press/v306/shi26y.html)、[Massive Activations](https://arxiv.org/abs/2402.17762) | 复核异常激活及干预问题边界，沿用既有逐算子记录 | 首个高误差层不等于根因；RMSNorm/FFN放大不是自动原创 |
| [BlockLock](https://arxiv.org/html/2611.06977) | 固定行/packed几何、配置级确定性合同及KV交接 | 早层固定形状必须与成熟稳定路径及批处理损失对齐 |
| [Request Order Matters](https://arxiv.org/html/2610.05833) | 滚动上下文、近似缓存刷新与历史实验协议 | 上下文变化的近似复用与本轮同上下文物理恢复不同；差别不是原创性证明 |
| [RISK-KV](https://arxiv.org/html/2610.29544) | 双侧锚点预测、实际替换后的NLL风险及联合非可加评估 | 近似预测与精确重放不同，但质量必须在功能指标上验证，不能由KV误差推断 |
| [The Illusion of Equivalence](https://arxiv.org/html/2604.15409)（新增直接数值竞争） | 普通缓存/无缓存FP16差异、残差激活干预与直接KV替换的证据限制 | 普通缓存轨迹已研究数值传播；本文提出的普遍化表述不能替代我们自己的BF16控制 |
| [Dynamic Flow, Static Graph](https://arxiv.org/html/2609.34727)（新增跨架构竞争） | NPU静态图尺寸、scatter/gather与动态复用 | 工作负载动态性与固定Graph的矛盾已有研究，GPU适配需额外机制证据 |
| [ReKV](https://arxiv.org/html/2611.08770)（新增恢复协同参考） | 层边界Hidden State、量化传输与后层重算；模型形状合成和真实权重结果分开 | 不能将KV作为Hidden State；传输/重算重叠已存在，应区分质量与服务边界 |

EC-Cache仍是Any-k方法学强基线；Mooncake/FlashInfer/Sarathi等保留官方来源。ECPrefix DOI与作者线索本轮再次检索，DOI工具不可访问，尚未获取合法完整论文或官方实现，继续BLOCKED；不声称超过ECPrefix。GhostServe沿用全文核查范围，尚无对齐部署。没有新资料不代表没有竞争贡献。

收尾补查：再次访问ACM官方ECPrefix PDF未成功；作者publication页HTTPS证书主机名不匹配，未绕过验证。[机构公告](https://storage.hust.edu.cn/info/1014/2001.htm)和[DAC会议页面](https://63dac.conference-program.com/presentation/?id=RESEARCH1632&sess=sess140)只有介绍，全文及代码仍未取得。

新增相关工作[Marlin，DAC 2026，作者版PDF](https://venero.github.io/files/publications/2026-DAC-2.pdf)：已阅读摘要与引言机制；它按Token/Head选择KV并重叠读取，具有近似稀疏KV/质量权衡，不能与保留完整历史的稀疏Query恢复混称。它约束“普通分层/按Head预取就是新贡献”的表述；尚未复现或进行公平性能对照，不据当前阅读声称全文无其他相关贡献。


## Phase 3D 独立研究记录

继承主线bf88255的真实实验、代码与失败记录，不复制模型、不新建公开仓库。本分支聚焦排除Host原型因素后的执行成本、原生MSA资格与真实混跑。当前CONDITIONAL GO于收窄问题；成熟基线已升级，但没有新的动态策略或恢复Goodput贡献成立。数据来源及未完成门禁见PHASE3D_REPORT.md与本分支更新后的PAPER_PLAN.md。


## Phase 3E 复核（2026-12-11）

| 来源及阅读范围 | 机制、直接借鉴与创新限制 | 本轮资格 |
|---|---|---|
| [AsymCache 原文 §§4.3、5.1](https://arxiv.org/html/2606.02964)、[官方 artifact](https://github.com/PKU-DAIR/AsymCache-Artifact) | 已有位置/Query 长度成本模型、边际淘汰、自适应 chunk；不能将普通查表和非连续批处理重新命名 | 继承 eb1f068/699ab0c 的 Adapted 原生路径；完整策略性能未复现 |
| [CacheFlow v2 §§3.1–3.2](https://arxiv.org/html/2604.25080v2) | 并发重算遇到加载边界后停止、批次 DP 与测得成本，直接约束“可撤销重算”宽泛主张；新增价值必须超过简单 admission 更新 | 论文机制对照，未部署完整代码 |
| [Holemiss RFC65172](https://github.com/vllm-project/vllm/issues/65172)、[PR70627](https://github.com/vllm-project/vllm/pull/70627) | 本日仍 open/Draft；PR 页面 head 仍为 5c77adf，依赖栈及作者 B300 资格不自动推广到 A100。RFC 对独立、混跑、异步、多洞分别资格认证 | 本项目未完成作者 CUDA 栈，不能声称超过 |
| [Continuum，机构技术报告](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2026/EECS-2026-234.pdf)，导论及 TTL 机制 | 保留带工具调用的多轮 KV，按重载成本、排队及 TTL 权衡；生命周期保护已有。技术报告不冒称已正式发表 | 未复现完整系统；本轮 Mooncake Trace 无 session/end 字段，不能伪造同等 lifecycle 实验 |
| [The Storage View of KV Cache，预印本 §§4.1–5](https://arxiv.org/html/2611.10178v1) | 区分单会话与跨会话状态；工作负载、session 和 completion 信号决定管理含义。其表征也明确不预测完整服务性能 | 普通热度不等于跨会话共享；本项目容量代理不得宣传为同级生产研究 |
| [RDD，NSDI 2012](https://www.usenix.org/system/files/conference/nsdi12/nsdi12-final138.pdf)、[Spark 持久化文档](https://spark.apache.org/docs/latest/rdd-programming-guide.html) | lineage 可重算、replication 降低恢复等待是经典权衡。KV 的因果依赖、有限精度和特定恢复算子需单独实测 | 理论/方法学参照，不把可重算冗余权衡当新问题 |
| [GreedyDual-Size 原作者论文](https://pages.cs.wisc.edu/~cao/papers/gd-size.html) | L + cost/size，包含 locality/cost/size；作为强简单策略，热度×成本不作为新贡献 | 本轮 CPU 代理用解析 causal-pair 工作量；未冒称实测 GPU 延迟优化 |
| [When the KV Cache Is Slower Than the GPU，新增预印本 §§4–6](https://arxiv.org/html/2610.21500) | 实际远端缓存命中可能慢于重算，固定引擎成本、队列与异步加载已被实证研究。直接竞争本轮实证论文，需强调精确 EC、同容错口径及恢复执行器审计的差别 | 作者 GLM/MLA、PCP8/B300 条件不与本项目 A100 数字拼接 |
| [PriorityFEC v4，新增预印本 §§III–IV](https://arxiv.org/html/2610.21390) | 按 KV 质量 utility 排序和流式 FEC 的 source/repair 调度。其 KV-zeroing 与部分保留质量目标不同于保留全部历史的合法精确恢复；但已强烈覆盖“KV 重要性驱动 UEP”的笼统贡献 | 未部署，不推测未读附录；新 ReplayAware-UEP 立项须正面对比 |
| [LMCache async loading，官方旧 in-process 文档](https://docs.lmcache.ai/kv_cache/async_loading.html) | lookup/prefetch 与 load 解耦，已区分 prefix 回退。页面明确该模式 deprecated，不能当最新 MP 功能全貌 | 机制参考；当前 native fixture 不是官方 connector 部署 |

ECPrefix DOI 本轮仍不可访问，公开检索未取得可核实全文与官方代码；保持 BLOCKED，不宣称代理实现超过原法。EC-Cache、Cake、Sarathi、Mooncake、FlashInfer、GhostServe 保留历史原文阅读范围及官方来源，本轮复查入口；没有新独立全系统复现。LayerCast/BlockLock/Vosti 仅作正确性背景，不恢复历史 seed 扫描。

上述区别不是原创性证明。最主要撞车风险：S 的取消/调度与 CacheFlow/Holemiss；E 的成本保护与 AsymCache/GDS、质量型 UEP 与 PriorityFEC；P 的“命中慢于重算”与新增远端 KV 实证。真正尚待证据的差别仅限精确可恢复集合、可执行计算预算和公平完整服务的联合影响。


## Phase 3E 续审（2026-12-12）

继续实际核查官方页面、论文HTML及PR，非仅名称检索。[Holemiss PR70627](https://github.com/vllm-project/vllm/pull/70627)仍为Draft，固定head线索仍为5c77adf，不能称已合并。Continuum机构报告、Storage View预印本的类别和生命周期字段要求未变。

新增直接邻近资料：

- [Budgeted KV-Cache Repair for Evolving Contexts，预印本](https://arxiv.org/html/2610.17338v1)，阅读§3.3、Appendix13–14。已有逐层打包、绝对因果索引、可复用tile计划及完整成本/数值边界分析；不能再把这些作为SparseReplay独立贡献。该工作修复编辑后的陈旧上下文，本项目恢复同上下文物理丢失，两者的有效KV前提不同。论文的混合陈旧轨迹分析不能直接解释为本项目旧Parity可用的精确状态。未部署作者实现，不宣称全面性能比较。
- [Contiguity, Not Importance，预印本](https://arxiv.org/html/2609.17983v1)，阅读问题定义和匹配干预。清洁状态移植与实际重算可能给出不同选择，编辑后的陈旧依赖不同于本项目同上下文有效历史。其对Oracle干预的约束可直接借鉴，不能将移植收益冒充可部署重算收益。未复现。
- [IBM/Supermicro/NVIDIA技术白皮书](https://redbooks.ibm.com/docs/MD260021/MD260021.html)，阅读环境、方法和三种基准。展示编码存储层上的KV复用应用，但比较整体存储复用与完整重算，并未隔离Parity相对同容量无编码+选择性回放的边际价值。硬件、模型及网络与本项目不同，厂商报告不冒称同行评审论文，数字不合并为本项目结果。

这些工作进一步收窄普通packed replay、形状成本和“KV存储可替代计算”的原创性空间；未发现同名论文不作为创新证据。本轮不因新增文献扩张数值研究。


### 主机恢复后补核（2026-12-12）

再次实际读取[Holemiss PR70627](https://github.com/vllm-project/vllm/pull/70627)与[CacheFlow v2](https://arxiv.org/html/2604.25080v2)。PR仍为Draft，页面最后提交线索仍为5c77adf；作者资格不等同本环境已部署。CacheFlow正文§3.2的实测插值成本、未缓存后缀必算及其与分层加载的依赖，进一步约束跨执行器的完整Forward消除假设。本轮只补读，不声称复现其策略性能。

补读官方[vLLM-Omni Mooncake KV/HS Cache设计](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/feature/mooncake_kv_hs_cache/)的失败/晚到与drain处理。这是Omni多模态KV/Hidden-State生命周期，不能当作本项目普通Transformer的已部署Connector或生产迟到频率。可借鉴校验与fencing边界；不因相同术语宣称独立恢复调度创新。
