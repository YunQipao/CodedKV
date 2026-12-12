# Draft: the marginal service value of coded KV restoration

An encoded read may reduce logical replay work without reducing service time. We connect verified RS recovery of actual BF16 KV to a paged replay executor and ordinary generation, accounting for loopback transfer, validation, decoding, private assembly, H2D, and output execution.

Two independent RS(6,4) stripes allow legal partial-versus-complete restoration comparisons. Reducing the remaining queries from 32 to 16 leaves replay latency nearly unchanged in the tested small-query shapes. Eliminating every remaining hole removes the additional forward. In a shared batch, restoring only one request does not remove the forward required by another. This is a measured non-additivity observation, not a novel scheduling algorithm.

The complete path limits its value. At 1.7B, the extra data path exceeds the replay saving in the tested 8K and 16K contexts. A 14B 8K pilot shows a small improvement over original-only replay, while replication remains faster in that injected layout. These few-input results do not establish overall Goodput or a production failure distribution.

A full-prefix byte-budget screen on public traces separates physical capacity, original coverage, and reliability. It contains no network or GPU timing and cannot support a service claim. The remaining research question is whether real missing-state frequency and capacity pressure create a reproducible region where coding adds value beyond direct reads, replication, and efficient replay.


## Phase 3E审查

Phase3E同路径预算与完整prefix配对容量继续收窄机会。旧HF消除Forward的预算不可迁移native；联合保护未通过真实C(S)和强简单策略门禁，不启动UEP。优先合并为实证论文，不宣称编码服务优势。


### Phase 3E恢复后最终边界

恢复后的原生混跑进一步确认必要尾部Forward仍存在，不以旧HF预算合成收益。正常容量、同容错覆盖及同路径网络/计算预算分层报告。未出现强简单策略无法替代的联合保护机会；继续暂停复杂联合调度。
