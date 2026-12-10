# Draft — replay stability observations

## Introduction

Selective restoration reuses historical KV while rerunning a small set of queries. It changes execution geometry without changing the intended context. The practical question is whether recovery can retain the numerical behavior expected from a matched serving path. Our current study investigates this question; it does not claim a replay-specific instability theorem.

## Background and closest work

Floating-point reductions and matrix kernels can depend on tensor shapes. Prior work already demonstrates early-layer amplification, massive activations, and batch-dependent inference. A useful recovery study must distinguish those mechanisms from effects introduced by mixing original and recomputed states. LayerCast and fixed-geometry approaches are required comparators, not optional related work.

## Numerical observations

On a fixed Qwen3-1.7B checkpoint and four synthetic 2K contexts, one width-32 recovery exhibits a worst-layer selected-KV difference of 0.4068 relative to width-16 recovery. The other three contexts remain below 0.018. Controlling the first eight layers lowers that measure to approximately 0.0132–0.0138 but does not ensure greedy sequence equality. Qwen3-14B does not reproduce the large anomaly in these four inputs, and some early controls increase its error.

A two-request native paged attention pilot reduces its worst discrepancy from 0.2295 to 0.0135 when projection and MLP shapes are separated for the first eight layers. Random-layer control also helps. This observation motivates further causal controls and gives no universal prescription for layer selection.

## Experimental methodology and limits

Models share checkpoint hashes, token IDs, absolute positions and the original immutable cache. Numerical references use the same decode route. Historical failures are retained, and new controls do not modify the sealed Phase 3B quality test. Geometry tasks may share the GPU under recorded memory budgets; their latency is exploratory. The execution-cost sweep uses an isolated admission window. Selected-KV metrics and full-context metrics use different denominators and cannot by themselves establish a replay-specific mechanism. Cross-family validation, operator-level attribution and independent quality evaluation remain incomplete.
