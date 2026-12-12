# 候选实证论文计划

中文：当纠删码遇到重算：LLM 服务中 KV 缓存恢复的实证研究。

English: When Erasure Coding Meets Recomputation: An Empirical Study of KV Cache Recovery in LLM Serving.

候选类型：系统性实证与评估方法论文。当前 CONDITIONAL GO 于整理和补关键证据，不承诺可正式投稿。

可立即写：问题定义、因果/身份/版本约束、三种公平口径、双数值参考、Host/Event/活动区间计时、原型对照反证、已有完整路径负结果、容量账本及数据限制。

仅 Motivation：旧 HF 长上下文加速、单历史极端误差、少 Query 平台、14B 少量净改善。不能作为最终普适发现。

尚缺：成熟同引擎公平开放环恢复比较；真实 Connector 的恢复需求/迟到分布；完整 EC 到 native 页的数据路径与容量维护；ECPrefix 正文；新混批独立质量。

贡献候选：可复查的恢复评估框架及负结果；计算节省不等于系统节省的完整成本证据；存储/可用性/质量口径的影响。尚未证明普适或已有工作未覆盖，不宣称新算法。

目标：先评估 HPDC/MLSys/EuroSys 实证适配或相关 workshop/技术报告；FAST/NSDI 完整系统和 ICML/NeurIPS 科学机制证据不足。投稿前检查届次与 track，不凭会议名字保证适配。

最主要审稿风险：增量不足、与远端缓存实证/AsymCache/CacheFlow 重叠、单 A100/loopback、官方基线不全、真实故障/生命周期缺失、混合不同阶段条件、样本量不足。

与 SparseReplay 只保留一个核心贡献载体；若未来调度成立再决定合并/划分，不重复投稿同一证据贡献。

Phase3E补充：624格CPU账本及144个三布局配对组可写入限定容量方法/结果；原生17个短输出样本只能说明功能，其中9次严格毒化门禁。尚无新增正式服务比较或新质量结论。稿件仍为有条件实证候选，不进入独立算法投稿。
