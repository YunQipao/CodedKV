# Phase 2.5 性能分析

## GPU 回放与 Cake

V0 和 V1 在同一 BF16 SDPA 模型、同条件 token 和相同洞上配对。V1 创建时仍有一份额外 GPU 工作区，摊销要求同一缓存身份重复使用。以 CUDA event 限定工作区生命周期，记录首次分配、恢复、首 token 与请求清理开销。只做 TTFT 对比会漏掉恢复私有行的后处理成本。在进入 timed repeats 前，V1 的首 token 完整 logits 须与 V0 位级相同。

独立 profiler 标记了完整缓存复制、清零、输入身份校验、mask/query、嵌入、Q/K/V 投影、SDPA、FFN、Index Copy、恢复私有行及 CUDA 同步。Profiler inclusive CUDA 时间可能有嵌套，单列时间不能相加替代 TTFT。

Cake V0 延续逐层 Reverse H2D、动态缓存追加与拼接。V1 将 chunk 离线打包至 pinned buffer，在预分配目标中用 CUDA events 协调正向计算、反向传输和 cache destination 切分。报告 staging 时间与 pinned 字节额外消耗。此实现为 Inspired，实体联合读取中的 Cake 路径受实际分片读和前缀计算控制。

## 编解码与持久连接

比较 ISA-L 参考路径、只校验一次的不可变接收、以及预分配恢复缓冲区。所有方案均使用 pinned manifest 和 SHA-256；每个恢复数据片再次校验。内核使用 ISA-L GF SIMD，输入持有 bytes 直至同步 C 调用完成；记录矩阵/表、分配、校验和内核时间以及序列化独立实验。连接对照在相同实体进程和帧协议内观察每次连接、持久连接、四键批量和单键 RPC。

Any-k、k-first、k+1、Delayed Hedge、队列感知和热点复制共享 transport、校验和 workload。迟到已发帧继续 drain 并计流量。被取消的排队发送在连接锁拿到后因状态检查而短路；已发帧仍读完对应私有 payload。三复制保障任意两节点失败，是与 RS(6,4) 同可靠性参考。

[GPU 表](results/phase2_5/processed/gpu.csv) · [GPU 算子](results/phase2_5/processed/gpu-profiling.csv) · [配对差异](results/phase2_5/processed/gpu-paired.csv) · [编码 CPU](results/phase2_5/processed/codec.csv) · [网络与策略](results/phase2_5/processed/storage.csv)

## 已测结论

| 16-token 中部洞 | 1K | 2K | 4K | 8K | 16K |
|---|---:|---:|---:|---:|---:|
| Prefix-Only，TTFT P50 ms | 33.70 | 40.03 | 82.75 | 208.88 | 587.85 |
| V0，TTFT P50 ms | 65.21 | 74.29 | 75.21 | 76.56 | 83.75 |
| V1，TTFT P50 ms | 64.68 | 73.54 | 74.47 | 76.59 | 81.54 |

每组 7 次配对。4K 时配对中位节省 0.98 ms，重采样 95% 区间 0.76–1.32 ms。16K 节省 2.03 ms，区间 1.25–2.69 ms。1K 区间跨零。4K 记录约 1.15 ms workspace 初始化和 448 MiB 私有缓存；恢复后的行清理约 1.27 ms，抵消短请求时的首 token 节省。4K V0 的 profiler 录得完整 backing copy 约 1.04 ms、回放 forward CUDA inclusive 17.55 ms、SDPA 7.46 ms、FFN 4.79 ms、QKV 投影 1.77 ms，后几项包含在 forward 内。mask/query CUDA 约 0.015 ms。原型的动态执行和实际计算远大于完整 clone 这一项，1K/2K 交叉结论没有因消除关键路径上的 clone 而翻转。

Cake packed 4K 的 TTFT P50 362.60→331.24 ms，8K 708.06→647.12 ms；4K 的离线打包为 161.44 ms 与额外 448 MiB pinned 内存，其 H2D 直读为 53.99 ms。当前同机代理的分块计算、驱动和重叠策略仍限制收益。四个上下文首 token 均与匹配 hit 一致。

RS(6,4) 每片 256 KiB 完整恢复耗时 2.105→1.119 ms（−46.8%）。原路径重复哈希 0.842 ms，优化后输入 SHA 0.837 ms、恢复输出校验 0.211 ms、矩阵表 0.65 µs、分配 0.77 µs、内核 57.26 µs。该对照一并去除了可避免的输入 bytearray 转换。优化后校验仍为主成本。4 个等长 key 的传输 P50 从逐个新连 1.350 ms 降到逐个持久 0.669 ms，再降到持久连接批量 0.318 ms。

独立测试三种布局，正常场景 Delayed Hedge 相比全量 Any-k 的接收量由 384 降至 256 KiB（−33.3%），成功均 180/180，P95 3.56→2.27 ms。单慢场景 9.07→8.86 ms、平均少收 6.04 KiB；两个相关慢节点 P95 9.09→9.33 ms；两节点缺失时 P95 8.19→11.17 ms，说明多发请求在故障场景确有价值。

在同 50% 预算的单慢场景，Delayed Hedge 与热点复制均 180/180，P95 8.86 对 17.21 ms；两缺失 180/180 对 101/180，复制成功子集 P95 6.84 ms。按同二故障保证与 200% 冗余三复制对齐，缺两节点时全量 Any-k 与三复制均 180/180，P95 8.19 对 10.60 ms；复制在三缺失仍能完成 147/180，RS(6,4) 为 0/180。结论受逻辑节点、注入时序和负载限制。
