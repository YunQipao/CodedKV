# When Erasure Coding Meets Recomputation

Working empirical draft. No novel algorithm or production advantage is claimed.

## Introduction

A KV cache is stored accelerator state that can also be regenerated. Erasure coding creates alternative exact retrieval paths, replication changes availability and placement, and selective replay reconstructs missing model states while retaining valid causal history. Their functional compatibility does not determine their system value. Extra retrieval, integrity verification, CPU decoding, host-to-device movement, and cache-page management can consume the computation saved by repair.

This study asks how recovery should be evaluated before developing another joint optimizer. We organize evidence by executor, hardware, model, cache coverage, availability guarantee, quality constraint, and timing scope. We retain experiments in which promising local mechanisms failed to improve complete service. The present artifact is an evolving measurement study; it does not establish a universal winning policy.

## Background and research boundaries

Systematic RS recovery requires enough independent, verified fragments from the same encoding version. A numerically close replay result is not exact side information for an old parity equation. Replay instead follows the original token positions and full causal dependencies from token embeddings through the necessary model layers. Cache bytes are not hidden states. Ordinary floating-point model execution can differ with shape; data exactness, valid computation, deterministic generation, and task quality are separate properties.

Cost-aware caching and recomputation are established ideas in GDS and RDD lineage. Cake and CacheFlow already overlap loading and computation; AsymCache provides non-contiguous attention and latency-aware residency; Holemiss is developing verified selective repair. We therefore use these mechanisms as baselines and distinguish an exact recovery opportunity from an independent research contribution. The Storage View of KV Cache and Continuum further show why session lifetime cannot be inferred from request popularity alone.

## Methodology

We preserve raw failures and record immutable source revisions, model file manifests, seeds, request schedules, ownership boundaries, and all offered outcomes. We distinguish equal physical space, equal fault guarantees, and equal original data coverage. These are alternative comparisons, not simultaneous equivalence claims. A transient unavailable read is not eviction or permanent node loss.

Performance timing separates host wall time, CUDA event intervals, kernel activity unions, copies, preparation, and service latency. Event intervals may include host launch gaps; overlapping kernels are not summed as active elapsed time. Paired differences are computed inside a configuration. We do not combine an HF materialization result with native-engine replay timing to synthesize a new service result. Quality references include matched full-hit decode and original full prefill. New mixed or multi-hole paths cannot inherit the sealed single-hole quality result.

## Experimental setup

The accepted historical GPU evidence primarily uses one A100 40GB and BF16 Qwen3-1.7B/14B; Mistral provides limited diagnostic architecture coverage. The native adaptation pins vLLM eb1f068 and custom FA 699ab0c, with documented metadata corrections. It is not a complete official AsymCache policy reproduction. Physical EC experiments use real BF16 state, ISA-L RS(6,4), logical loopback nodes, integrity checks, private page installation, and included HF generation. They are not RDMA measurements or the native mixed-serving executor.

Public Mooncake conversation and tool-agent traces provide full prefix hash chains and lengths. Byte accounting covers complete 512-token objects, with geometry from the actual models. These traces do not expose session identity or session completion. Our replacement-policy screen consequently reports coverage and an explicitly analytical work proxy; it cannot establish lifecycle-aware service Goodput.

## Restricted observations

After capturing a matched fixed-plan forward, the earlier small-query plateau is not universal: 1.7B four-request 8K cases with 16 and 128 queries per request take approximately 11.05 and 19.32ms, versus approximately 30ms in eager execution. This control removes a prototype confound rather than introducing a hardware theory.

The complete physical fixture shows why cancelling a replay forward is insufficient to establish a service win. In the tested 1.7B cases, extra receive/verify and H2D time exceeds the avoided replay interval. A small 14B pilot has positive net savings against original reads and replay, but remains slower than the protected replica placement. These are bounded inputs and fault layouts, not a population estimate.

A native asynchronous-loading qualification transfers actual BF16 pages over TCP, verifies their identities and checksums, and installs completed loads only into privately owned native pages before binding. The accepted functional pilots cancel complete aligned replay windows when validated data arrive. They support a lifecycle mechanism already available to simple late binding, not an independent scheduling advantage. Co-located GPU activity excludes their timings from formal performance conclusions.

## Limitations and missing decisive evidence

No mature-engine recovery policy has demonstrated new Goodput gains here. Complete ECPrefix and Holemiss qualifications remain missing. The current full EC fixture still differs from the native engine. New mixed/multi-hole quality non-inferiority is untested. Historical synthetic fault rates are not production frequencies; finite-capacity accounting is not a timed serving simulator. A broader empirical claim requires stronger matched baselines, real demand characterization, and controlled paired service measurements.

## Discussion

The useful question is not whether a fragment or token was recovered, but whether a legal alternative changes the executable critical path enough to repay its complete resource cost. Non-additive GPU execution and MDS recoverability must also be measured separately. These principles guide further experiments; they are not presented as a new caching theorem or evidence that all coding-based recovery is ineffective.


### Recovery elimination depends on forward composition

The new native multi-hole qualification exposes a further structural control. Two aligned restoration windows contribute 128 positions to a prefill that also contains 16 ordinary uncached tail positions. With one validated window accepted, that prefill has 80 positions; with all accepted, it still has 16 positions and still executes. The separate replay-forward stage in the historical HF fixture therefore does not exist as a removable stage in this native request. Exact repair changes the shape of a necessary shared forward. This observation is limited to the measured native plan, and does not measure its latency saving. It rules out transferring a zero-query branch saving across these executors without remeasurement.
