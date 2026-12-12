# 最接近工作与实证边界

| 工作 | 已覆盖 | 当前可区分的问题 | 风险 |
|---|---|---|---|
| EC-Cache/ECPrefix | 编码替代路径、Late Binding/条带与流水 | 可合法重算对象的实际服务成本 | ECPrefix 全文仍缺，不能声称全面覆盖差别 |
| GhostServe | checkpoint 的编码/重算协同 | 正常缓存读取及可重算容量口径 | 普通 EC+重算不新 |
| Cake/CacheFlow | 读算并发、停止重算、批次/层/设备成本规划 | 精确可恢复集合及已有路径成本审计 | 边际非可加和取消已有强竞争 |
| AsymCache/Holemiss | 成熟非连续恢复、成本缓存、混批 | 异步原片何时能改变实际计划 | 本项目全策略/官方 Holemiss 未完成 |
| The Storage View / Continuum | session/共享/lifetime/TTL | 冗余机会成本与实际恢复计算 | 当前公开 Mooncake 字段不足以同等研究 |
| RDD/GDS | 可重算数据容错、成本大小缓存 | GPU 执行形状/精确字节约束 | 不能重述经典权衡为新理论 |
| When KV Cache Is Slower Than GPU | 真正远端命中变慢、固定开销、异步与队列 | EC/复制/重算的公平故障与容量比较 | 实证论文最直接新增竞争者 |
| PriorityFEC | KV utility 排序、Streaming FEC、source/repair调度 | 全部因果历史保持与无损恢复，而非丢 KV 的质量权衡 | UEP 宽泛主张碰撞强 |
| 数值混沌/LayerCast/BlockLock | 普通误差/形状/稳定计算 | 双参考评估作为系统研究方法 | 当前无 Replay 特有理论贡献 |

实际原文入口、阅读章节、复现状态见 ../../LITERATURE.md。未检索到同名论文不是原创性证明。

续审：Budgeted KV-Cache Repair（arXiv2610.17338，§3.3及附录13–14）已覆盖逐层打包、索引因果Attention、复用执行计划和数值/完整成本边界；Contiguity, Not Importance（2609.17983）区分清洁状态移植与实际重算。两者的陈旧上下文前提与同上下文物理恢复不同，但不能将普通packed执行或Oracle诊断重新包装。IBM技术白皮书有编码存储上的KV复用应用，未提供本项目所需的独立Parity边际对照。原文链接和阅读范围见LITERATURE续审。
