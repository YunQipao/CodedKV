# Draft: separating runtime overheads from sparse restoration costs

Selective cache restoration changes the queries executed by a model while retaining its causal history. A system study must establish whether fewer queries reduce execution cost after mature runtime optimizations. Our controlled study compares identical fixed page ownership and model calculations in static eager execution and CUDA Graph replay.

On an A100, the small-query plateau in the earlier Python executor largely disappears after capturing host dispatch. At 8K with four 1.7B requests, per-request widths 16 and 128 take approximately 11.05 and 19.32ms, compared with roughly 30ms in static eager execution. The graph and matched eager path produce byte-identical KV in all 36 cross-model plans. This is a runtime control, not a novel kernel or a production scheduling result.

We build the pinned official MSA component and an isolated A100 adaptation of the serving stack. Native cache-repair hooks execute paged replay without dense conversion on two model sizes. An open-loop no-recovery capacity sweep establishes that high offered rates can already saturate the engine. These results remove weaknesses in the earlier baselines; they do not establish an improved dynamic recovery scheduler.

The unresolved question is whether a recovery-specific decision can improve a mature engine beyond admission updates, ordinary batching, and a simple measured cost table. Position-aware costs and non-contiguous attention already appear in AsymCache, and ordinary graph execution is established practice. No independent algorithmic contribution is claimed at this stage.


## Phase 3E review

No independent scheduling advantage is established. The received native TCP qualification is functional only; a normal suffix and recovery share prefill, while new decode co-forward results are uncollected. Formal policy serving and fresh mixed-quality gates remain incomplete. Preserve the mature platform; prioritize the empirical study and do not develop a complex optimizer without another legal execution boundary. See PHASE3E_REPORT.md.


### Phase 3E恢复后最终边界

主机恢复后已取回5例真实已有Decode+恢复同Forward，功能缺口解除；它们仍有GPU共享，不用于性能。正常服务日志配对另表校准。同最终admission重复重规不增加可用数据，停止这一限定复杂算法候选；跨chunk独立增量仍证据不足。
