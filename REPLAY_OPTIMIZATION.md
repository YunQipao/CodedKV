# Phase 3A 稀疏回放

等长批量和填充后的 Ragged Batch 具有每行自己的绝对位置与因果掩码。填充 Query 可以计算但禁止写入。各行已缓存的正确信息从不可变源复制到各自的私有工作区，仍需拷贝 dense backing。它是与 serial 相比的正确性和成本对照；分页、无复制、混合 Decode/Prefill 和 CUDA Graph 暂未实现。成熟对照是 Holemiss、FlashInfer Paged/Ragged/Cascade 与 AsymCache Multi-Segment Attention。 [FlashInfer KV 布局](https://github.com/flashinfer-ai/flashinfer/blob/main/docs/tutorials/kv_layout.rst) · [AsymCache](https://arxiv.org/abs/2606.02964)

## 共享 Prefix

Mooncake 公共聊天和工具 Trace 分别含 12,031 / 23,608 个请求。按已知前缀 512-token block hash 检索同一时间窗中与已有请求共享的最长完整前缀，且各候选请求至少保留一个后继 Query。25/100/500 ms 结果一致：两份数据各仅 1,180 个不同时间点，记录间隔约 3 s，细窗口内的候选主要来自同一时间戳。聊天和工具各有 10,851 / 20,154 个请求与同一窗口较早请求共享至少一块。共享 ≥4K 为 0 / 8,027。输入本身 ≥8K 的 5,412 / 5,121 个请求中，达到该共享长度的为 0 / 218。相同时间桶内的行序可变；没有实际恢复请求身份、KV 驻留和调度共同就绪信息。 [Mooncake 数据说明](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release)

四条请求共享同一 512-token 前缀的 CPU Attention 控制在所有私有历史均按绝对位置遮罩时，将共享和私有两段的 log-sum-exp 合并。对 FP32/ BF16 输入，以 FP32 累加的未拆分实现作参照，最大绝对误差分别 1.64e−7 / 2.24e−7；4 条请求的 BF16 逻辑重复 backing 差值为 786,432 字节。没有测量 HBM 带宽或相对成熟 Cascade kernel 的收益。该数学合并已有成熟实现。 [FlashInfer Cascade](https://flashinfer.ai/2024/02/02/cascade-inference.html)

## 已运行的批量对照

小 Qwen3 fixture 的两条不等长、非连续位置在 FP32/BF16 下保留全部未重算 KV。真实 Qwen3-1.7B BF16 的 512-token CPU 配对测试（每条 16 Query，5 次正式重复）中，B2 的串行/批量中位数为 2,084.78 / 1,774.99 ms，B4 为 4,158.47 / 3,206.73 ms。两组的选中 KV 相对串行最大层 L2 均为 0，未触碰其余 KV。CPU 512-token 组合运行在完成等长组后触发 210 s 超时，保留部分输出和失败日志；异长对照单独降低到 256-token。GPU 利用率、与普通推理解码的干扰、以及成熟 CUDA kernel 的对照待资源可用再做。 [可复算汇总](results/phase3a/processed/summary.json)

同一真实权重的缩小异长组（4 条请求，16/32/64/32 Query，256-token，每种 3 次）中，串行 7,522.57 ms，填充批量 11,392.30 ms。所选位置与串行相对 L2 为 0，原始未改位置逐字节一致。约 51.4% 的回退说明应提供真正的 ragged 支持，并用长度分桶和串行作为强对照。普通推理执行器和 GPU 情形尚待对比。

## A100 等路径对照

2026-12-09 至 2026-12-10 的独占单卡窗口，用真实 Qwen3-1.7B 权重、BF16、SDPA 和固定 seed 4096 测试 8K/16K。每格两次预热、三次正式测量，轮换方法顺序。逐请求 B=1、整批和按宽度分桶共用同一准备与回放函数。参照仍用独立逐请求 replay。所选 KV 的逐层最大相对 L2 小于 0.05，整组实测最高约 0.0201，所有未重算位置逐字节保留。该门禁衡量计算一致性，输出质量另外检查。

| Context | Query 宽度 | 逐请求 ms | 一次整批 ms | 宽度分桶 ms |
|---|---|---:|---:|---:|
| 8K | 16×2 | 60.39 | 37.27 | — |
| 8K | 16×4 | 120.38 | 50.49 | — |
| 8K | 16, 32, 64, 32 | 123.45 | 54.62 | 100.27 |
| 16K | 16×2 | 95.88 | 61.11 | — |
| 16K | 16×4 | 192.33 | 85.99 | — |
| 16K | 16, 32, 64, 32 | 197.97 | 91.43 | 162.10 |

时间为缓存准备和同步前向的墙钟中位数。16K 异宽组的整批准备从 15.68 ms 增至 18.27 ms，前向 CUDA Event 从 181.93 ms 降至 73.08 ms。整批比逐请求少约 54% 回放墙钟，虽计算了 256 个位置、有效位置为 144。该对照的工作区仍为 dense backing，单卡峰值 allocated 17.82 GiB。CUDA Event 包含流上执行和间隙，GPU occupancy、HBM 带宽、排队成本及混跑 Decode 的 TPOT 仍需分别测量。官方 Holemiss 的 B300 混批补丁早已覆盖相近方向，A100 结果支持后续做生产级对照，单独立项证据仍不足。 [复算 JSON](results/phase3a/processed/a100-replay.json) · [自动生成图](results/phase3a/figures/a100-replay.png)
