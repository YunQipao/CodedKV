# 面向完整回放消除的编码读取

英文题目：Replay-Eliminating Erasure-Coded Retrieval。

研究问题：在合法编码可恢复集合约束下，Parity 是否能够消除整次回放，而非只缩减对 GPU 时间影响很小的 Query 数？容量与可靠性收益是否能补偿维护和传输？

贡献候选是以完整回放消除作为实际成本目标的编码读取机制，目前仍是假设。已成立事实是历史 RS 精确恢复、3B 单原片缺失的 224 Token 节省，以及 3C CPU 实体字节容量扫描中同二节点容错预算的 RS 命中增量。未取得新 GPU 联合策略或 Goodput 数据。

可作 Motivation 的事实是功能互补与系统收益不一致、Partial Query 平台、容量较大却不一定命中更多。零 Query 显式跳过不能证明 Parity 消除相应 GPU 时间。不能支持已超过 ECPrefix、总体 RS 优于热点复制、真实故障频率或生产系统收益。

最接近工作为 EC-Cache、ECPrefix（全文仍 BLOCKED）、GhostServe、CacheFlow、优化 Hedge/Mooncake/复制。需区别编码矩阵约束和边际重算规划；优化目标换名字不是新贡献。

可用图表：历史通信/Parity 次数与开销表，3C 多容量命中曲线，固定页池成本图。缺少的决定性实验：匹配状态真实恢复最后一个 Block 的完整路径；同一最强无编码调度下的合法 Parity 触发；真实工作集 KV 字节与维护负载；失效概率和容错预算；独立开环 Goodput；ECPrefix 全文。

潜在审稿意见：最后一片价值是否只是固定 Forward 开销？真实消除机会有多少？容量扫描是否由过粗 Prefix 对象人为产生？是否可用三复制/直接迟到读取覆盖？原题仅保留 CONDITIONAL GO，暂停复杂全局优化器。有限场景机制验证后可考虑 HPDC/INFOCOM；现有证据不足正式系统论文。
