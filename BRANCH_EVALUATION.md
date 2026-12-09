# 研究分支与准入

| 方向 | 当前状态 | 实际需求、竞争工作、证据缺口 |
|---|---|---|
| A 延迟绑定与原 CodedKV-Read | CONDITIONAL GO | GPU 排队期间有机会避免已排队重算。传统持久读取已经很强；历史样本的 Parity 边际贡献小。优先实测纯原片 late 与同计划 Hybrid late，两种模型、独立负载、完整 offered Goodput。单 A100 可做首轮。EC-Cache 已有分片级 late binding，不能以命名或通信层机制为贡献。 |
| B 分层渐进 | EXPLORE | 计算顺序正确性通过 CPU 验证。Cake、CachedAttention、ScoutAttention、ECPrefix 已覆盖不同形式的重叠；只在与同组粒度的普通异步预取相比，额外编码恢复/重算获益时继续。需一张可独占 GPU 与实体读 trace。 |
| C 稀疏批量/共享 KV | EXPLORE | 批量可保持逐行正确性，工具 Trace 含一些长前缀候选。已有 Holemiss、PagedAttention、FlashInfer Cascade、AsymCache；单纯套用 Cascade 或去 clone 不构成新贡献。关键验证为混合负载下恢复和正常请求的尾部表现以及 HBM 测量。 |
| D 低开销编码读 | EXPLORE | 传统 Hedge 与减少复制已有收益，作为工程参考。多级容量及计算消费变化能否使分块带宽信用获益，尚缺真实工作负载证据。需要单 GPU、多逻辑存储进程、匹配同空间及同可靠性。 |
| E 数值一致性 | EXPLORE | 现有漂移最符合形状、BF16 误差与 near-tie；单纯展示漂移不足以立项。BlockLock、Vosti、LLM-42 已处理不同执行路径的一致性。只有区别于 Chunked Prefill 的可预测、高风险现象及低成本缓解才建议独立立项。 |
| ECPrefix 官方 / Holemiss CUDA | BLOCKED | 正文或兼容环境的外部缺口。仍保留现有 Inspired 代理，其结果不能用于正式胜负声明。 |

Phase 2.5 对特定实现的负面结论仍成立。当前无独立分支达到立项条件。优先验证 A 的 Parity 边际贡献，其次用成熟算子或接近生产的实现验证 C。在这两个对照建立前，分层 overlap、新内核、系统级 Oracle 的证据成本更高。
