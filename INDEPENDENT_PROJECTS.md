# Phase 3B 独立研究项目

| 方向 | 当前决策 | 独立立项前仍需验证 |
|---|---|---|
| SparseReplay / ElasticReplay | **CONDITIONAL GO** | 16K 异宽的原生页式选中工作负载有实际加速。多种配置未过严格门禁。以 AsymCache 的 MSA/adaptive chunk 与 Holemiss 混批作为接近的强对照。用真实迟到事件证明动态工作量选择超越普通 admission 更新加分页批处理，并测普通请求 TPOT。 |
| ReplayStability | **EXPLORE** | 已知 CUDA 反例与 CPU 的区别可复现，独立研究需定位首个算子并在多个输入/规模上验证传播。关键竞争为固定形状、批不变内核和激活 outlier 研究。 |
| CodedKV-Read | **CONDITIONAL GO，限目标场景** | TCP 单原片实际缺失和受限容量有精确恢复增量。固定窗口限量 Parity 有吞吐字节和精确完成的取舍。现无同等晚绑定/GPU 回放与实际容量、故障分布下的联合 Goodput 证据。 |
| 分层恢复 | **EXPLORE，停在先导** | Phase 3A 已有 H2D 重叠。CacheFlow、AsymCache 和 AnchorKV 提高新颖性门槛。有真实分层消费和可缩减 pending 状态时才开展新增对照。 |

本阶段的先导数据不足以启动独立公开仓库。保持实现与结果在独立 `phase3b` 分支；下一轮资源优先用于质量合格的 GPU 分页混跑与直接复现 AsymCache。只要简单 admission 策略可以得到同样的实际工作量，就不把重命名后的组合当新机制。
