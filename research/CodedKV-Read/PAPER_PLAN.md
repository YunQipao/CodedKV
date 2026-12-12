# 编码恢复何时能真正消除回放成本

English: When Does Erasure-Coded KV Retrieval Actually Eliminate Replay Cost?

研究问题：合法可恢复集合下，最后缺片是否带来不可由原片/复制替代的服务收益？不以节省Token数作为目标收益。

正文事实：两个独立RS(6,4)条带、真实全层BF16 KV、持久TCP、校验/解码/H2D/Graph Replay/32Token生成贯通；32→16Query几乎不降低Event，全部消除才省Forward；共享批次中只消除一个请求不消除整批Forward。1.7B8K/16K受额外读取抵消；14B8K一输入三重复改善约4.2%但仍慢于热点及三复制。432格完整前缀KV字节账本显示容量/可靠性口径的重要性，不是Goodput。

仅Motivation：历史容量摘要纠错、Parity功能恢复次数和旧Hybrid负结果。不能支持编码总体优于复制/原片、稳定系统Goodput、已超过ECPrefix或真实故障频率。零Query差值不是服务收益；本轮使用实际完整路径。

最接近研究：EC-Cache、ECPrefix（仍BLOCKED）、GhostServe、CacheFlow、Mooncake和成熟Hedge。边际非可加性已存在于计算/I/O规划，编码矩阵约束需产生额外可审查贡献。

可用图表：physical.csv、capacity.csv/png及历史通信。决定性缺口：正式同引擎开环恢复混跑；真实独立缺片/可用性频率；多个布局与Prompt配对统计；维护与容量收益进入同一个实体服务；ECPrefix全文。无需继续复杂全局规划以迎合预期。

结论：收窄CONDITIONAL GO，仅保留真实缺片且高Replay成本的区间；暂停普通全量Hybrid及复杂联合调度。当前可写机制与边界技术报告，正式HPDC/INFOCOM论文仍缺决定性证据。ReplayAware-UEP不启动，布局创新尚无充分证据。


## Phase 3E审查

Phase3E同路径预算与完整prefix配对容量继续收窄机会。旧HF消除Forward的预算不可迁移native；联合保护未通过真实C(S)和强简单策略门禁，不启动UEP。优先合并为实证论文，不宣称编码服务优势。


### Phase 3E恢复后最终边界

恢复后的原生混跑进一步确认必要尾部Forward仍存在，不以旧HF预算合成收益。正常容量、同容错覆盖及同路径网络/计算预算分层报告。未出现强简单策略无法替代的联合保护机会；继续暂停复杂联合调度。
