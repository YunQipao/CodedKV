# 少算 Query 为何未必更快

英文题目：When Fewer Queries Are Not Faster: Execution-Aware Sparse KV Restoration for LLM Serving。

研究问题：真实分页回放的小 Query 范围里，逻辑 Token 缩减与实际执行时间是否解耦？如何在异步读取中识别能够消除真实 GPU 工作的恢复机会？

贡献候选为实测成本边界、动态恢复的执行成本模型、以及与普通推理资源竞争下的调度。分页、Ragged、按成本调度及简单查表本身已有工作，当前没有新算法成立。

已验证事实：在指定 A100、1.7B、固定页池下，16K Batch 1 的每请求 1–128 Query 墙钟约 26.3–27.0 ms；简单常数模型在独立 16K 配置的 MAPE 约 2.29%。该局部模型没有证明跨硬件或策略排序。零 Query 分支显式跳过 Forward，不能冒充远端恢复耗时。3B 144→36 近似不变可作 Motivation。旧串行 HF 混跑的负结果可以报告为原型限制，不能当生产引擎性能。

最接近工作为 AsymCache 非连续 Attention、位置成本和 Adaptive Chunking，Holemiss 混批，FlashInfer/FlashAttention Paged Ragged，Sarathi Chunked Prefill。必须先完成 A100 同代码对照。不能支持已超越这些方法、在线 Goodput 提升或 HBM 带宽结论。

可用图表为 3C 自动 cost.png 与 3B Ragged/动态预算结果。缺少决定性实验：完成官方 AsymCache 栈；真正 Continuous Batching 与 Paged Decode 生命周期贯通；正常负载容量曲线；开环 mixed 请求与迟到 KV；单层算子/硬件计数器定位平台根源；跨模型独立成本配置验证；与普通 admission 更新加查表的消融。

潜在审稿意见：平台是否来自 Python/每层固定开销？128 Query 是否足以代表工作负载？简单成本查表是否足够？恢复比例是否真实？无恢复引擎本身是否饱和？当前保持 CONDITIONAL GO。优先机制实证的 HPDC/MLSys 路线；生产在线收益缺口补齐前不按 NSDI 完整系统投稿。

补充事实：跨页256–1024Query的耗时明显增长，扩大域的常数预测误差15.11%。论文只能描述局部平台；尚未证明硬件固有阶梯或新策略收益。
