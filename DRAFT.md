# Draft: a controlled study of selective-replay numerical behavior

Selective replay combines retained KV with state computed through a different execution shape. That observation alone does not establish a distinct instability mechanism. We compare ordinary full and chunked prefill, singleton replay, packed replay, and offline cache mixtures on the same selected positions and teacher-forced histories, using full-prefill and singleton references separately.

The historical 1.7B width-32 counterexample has a maximum layer error of 0.41531 relative to full prefill; ordinary chunk-256 prefill reaches 0.46718 on the identical selected positions. New 14B and Mistral diagnostic inputs do not reproduce that magnitude. Replacing obsolete hole state or future KV does not change the repaired state, whereas changing valid causal history does. These are causal access controls, not proof of a replay-specific amplification theorem.

A versioned STORE/GET prototype evaluates four contexts through sixteen legal restorations. Repeated restoration of one region stabilizes after the first iteration, and forward and reverse schedules produce the same final state in the tested coverage. This bounded negative result argues against an unconditional recovery-history accumulation claim.

The matched reference matters behaviorally: one of four native 14B ordinary full-prefill generations differs from full-hit generation, while all ten native-repair comparisons match that full-hit reference. These functional pilots are not new task-quality guarantees. Prior numerical-instability, LayerCast, BlockLock, and cache-equivalence studies constrain novelty. A distinct mechanism or a competitive mitigation remains unproven.


## Phase 3E review

Independent numerical algorithm development is paused. No new numerical experiment or quality guarantee is added. Retain the matched Chunk counterexample, repeated-recovery negative result, and sealed-quality boundaries. Support the main empirical study without claiming a replay-specific mechanism. See PHASE3E_REPORT.md.


### Phase 3E恢复后最终边界

恢复连接未触发任何新数值网格。此前封存质量协议未重用；新多洞/混批只有功能门禁，尚无新质量非劣效。独立数值算法和独立投稿继续暂停。
