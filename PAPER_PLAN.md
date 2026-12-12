# 排除运行时因素后的稀疏KV恢复成本

English: Separating Runtime Overheads from Sparse KV Restoration Costs.

研究问题：成熟分页/Graph执行后，哪些变量仍影响恢复边际成本？候选新调度贡献尚未成立。

正文事实：36个固定计划Graph与匹配静态Eager KV逐字节一致；1.7B 8K B4的16/128Query，Eager约30.74/30.27ms，Graph约11.05/19.32ms。14B验证效应不同。相同Token的段数/物理页/COW影响剩余代价；CUDA Event不是纯GPU计算，Profiler活动并集另算。官方MSA已编译，24格数学门禁通过；短段显式适配不称原始全系统。

Motivation：历史144→36延迟平台、旧串行HF正常TTFT>6秒。不能将这些当硬件定律或生产级收益。普通Graph、Ragged、成本查表、位置感知均非新贡献。

强竞争：AsymCache、Holemiss、FlashInfer/FA2、Sarathi、vLLM Graph，以及NPU Dynamic Flow Static Graph。现有引擎已覆盖大部分基础执行机制。本轮普通v0连续批处理、两个模型的原生分页修复和同Forward混跑先导已跑通；开放环只完成正常请求。

可用图：3D graph-cost.png、graph.csv、msa.csv和正常服务容量数据。决定性缺口：任意短段/多洞与独立质量资格；完整官方策略对照；开放环恢复混跑及强调度比较；迟到集合变化在实际成本下相对简单admission+batch的增量；独立复用配置和真实恢复需求频率。

风险：收益来自Python修复；Graph绑定固定计划而不可服务；重复AsymCache；恢复比例人为。原“Query少却总是一样快”的普遍假设NO-GO；更窄的执行机制CONDITIONAL GO/EXPLORE。优先补齐成熟引擎资格后再评估HPDC/MLSys，尚不支持NSDI系统投稿。


## Phase 3E review

No independent scheduling advantage is established. The received native TCP qualification is functional only; a normal suffix and recovery share prefill, while new decode co-forward results are uncollected. Formal policy serving and fresh mixed-quality gates remain incomplete. Preserve the mature platform; prioritize the empirical study and do not develop a complex optimizer without another legal execution boundary. See PHASE3E_REPORT.md.


### Phase 3E恢复后最终边界

主机恢复后已取回5例真实已有Decode+恢复同Forward，功能缺口解除；它们仍有GPU共享，不用于性能。正常服务日志配对另表校准。同最终admission重复重规不增加可用数据，停止这一限定复杂算法候选；跨chunk独立增量仍证据不足。
