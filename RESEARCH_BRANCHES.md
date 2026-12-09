# Phase 2.5 独立研究方向审计

每个方向保留一个可证伪问题和启动条件。历史分支不参与结果选择。任何启动决策依赖独立测试、最强可执行基线与清楚的故障边界。

| 候选方向 | 最接近工作 | 需要验证的差异 | 应用与资源 |
|---|---|---|---|
| 联合 CodedKV-Read | ECPrefix、EC-Cache、Holemiss、Cake、PriorityFEC、ReKV、CacheSched | 固定条带与同上下文、部分丢失条件下，可合法行动集合中同时存在直读、精确 EC、局部 replay，并能在同预算下稳定提高 Goodput 或降低尾延迟。 | 需受控异构链路、有持久争用的缓存节点、至少两种模型和召回公平的强基线。单 A100 能完成证伪，系统验证还需网络资源。 |
| 高效 Query-Hole | Holemiss 和 PagedAttention、CacheBlend、SAFE-KV | 在共享不可变分页 KV 与公平的原生 replay 下，减少稀疏 Query 的传输或调度成本。单纯去除 HF 整体复制属于基线修复。 | 单 GPU 可分析 kernel launch、HBM 与 mask 的瓶颈。独立价值需要可移植的 kernel 或调度机制及 paged 对照。 |
| 低开销编码 KV 读取 | EC-Cache/ECPrefix、Mooncake、传统 hedging 和热点复制 | 需要 KV 特有的数据布局、失效代价或跨资源配合机制。连接复用、消除重复 SHA、定时有限 hedge 作为已有机制对照。 | CPU、单 GPU及多物理节点可依次验证。较优的路径会随对象尺寸、故障位置、热点和资源预算改变。 |
| 选择性重算数值漂移 | Vosti、LLM-42、CoRun、BlockLock、vLLM Batch Invariance、Holemiss | 找到同历史、同 causal 状态、匹配后端条件独有的误差结构，或有明确开销优势的校验/纠正机制。普通 near-tie 与自回归放大已有系统性解释。 | 两种规模和多种后端可开展诊断。独立立项还需分层误差预测、低开销验证和可迁移结果。 |

不设置独立新仓库。详细立项意见与各方向适用边界见 [RESEARCH_DECISIONS.md](RESEARCH_DECISIONS.md)。
