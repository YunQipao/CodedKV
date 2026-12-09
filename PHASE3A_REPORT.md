# CodedKV-Read Phase 3A

**阶段状态 PARTIAL。建议优先投入生产可比的批量 Query-Hole 验证。** 单张 A100 的两轮真实 BF16 KV 试验表明，延迟绑定能用迟到原片消除重算。当前带 Parity 的组合多收数据，在续跑的七个场景中 Goodput 均低于纯原片延迟绑定。稀疏批量缩短了独立回放，分层预取也缩短了局部恢复。

## 主机制

Phase 2.5 的正常 Hybrid 有 175 MiB 迟到候选在 worker admission 前收齐。按独立分片去重并假设校验通过，115.5 MiB 具备使用价值，原片 112 MiB。原片即可消除 15/18 次完整回放，Parity 额外至多 1 次。单慢突发原片可消除 4/18 次，额外 Parity 为零，三节点缺失无可用分片。这些是固定历史的反事实机会。

用 A100 Qwen3-1.7B、8K/16K、相同 64-token 未命中后缀做实体对照。首轮 576 条测试请求用于诊断。续跑按三布局配对，单独结束预热，并交叉负载及故障。1,512 次测试请求全部完成，817 次达联合 SLO，匹配 Full Hit 的 2–4-token Greedy 序列一致 1,512/1,512。946 条精确路径的首步 logits 逐位相同。

| 续跑对照 | 固定 → 延迟 replay token | 避免完整 replay | 联合 SLO |
|---|---:|---:|---:|
| 无编码 Query-Hole | 3,536 → 1,072 | 53，均由原片 | 110 → 114 / 168 |
| RS(6,4) Hybrid | 4,816 → 1,120 | 64，63 用原片，1 借助 Parity | 105 → 99 / 168 |

Hybrid late 的 789.25 MiB 决策后接收量中，395.50 MiB 被采用，均为原片。纯 late 采用 250.25/250.25 MiB。Hybrid 的 28 次解码使用已于临时决策前到达的 Parity，较纯 late 没增加精确完成，接收流量多 54.4%。单慢高负载的 Goodput 为纯 late 3.52、Hybrid late 1.97、同空间热点复制 1.02 请求/s。三节点缺失时纯固定与 late Query-Hole 为 2.54 和 2.53，请求仍需要回放。正常低负载 Direct、两种 Query 与 Hybrid 的 Goodput 都约 6.2。完整表含 TTFT、TPOT、联合 SLO、流量分布及探索性 seed bootstrap。 [在线方法](LATE_BINDING.md) · [首轮汇总](results/phase3a/processed/a100-initial.json) · [配对续跑汇总](results/phase3a/processed/a100-paired.json)

## 独立研究方向

| 方向 | 证据和决策 |
|---|---|
| A 原 CodedKV-Read | **CONDITIONAL GO**。保留原片 late 和真实 Parity 增量的窄验证。当前编码策略相对最强无编码对照的联合收益假设在实体先导运行中不成立。 |
| B 分层渐进 | **EXPLORE**。8K 双洞 4 层组 65.67 → 41.14 ms，8 层组 65.65 → 44.00 ms。与匹配 replay 的 KV 及首步 logits 逐位一致。CacheFlow、Cake 已覆盖重叠机制，独立价值取决于分层消费时间与编码解码的额外作用。 |
| C 高效 Query-Hole | **CONDITIONAL GO**。同一准备与计算路径上，16K 四条等宽 192.33 → 85.99 ms，异宽 197.98 → 91.43 ms，独立回放快约 54%–55%。8K 四条等宽 120.38 → 50.49 ms。逐行保留 KV 不变。仍需成熟 paged replay 与混跑普通 Decode 的 TPOT。 |
| D 低开销编码读 | **EXPLORE**。高负载下 Hybrid 可胜同预算热点复制，纯回放更强。容量受限、同可靠性及真正网络传输未形成正式对照。 |
| E 数值稳定 | **EXPLORE**。8K 合成形状对照 8/8，2K 的两个填充宽度出现高逐层 KV 相对误差。旧 14B 自由生成失败继续保留。 |

共享前缀的数学合并通过 CPU 对照。公共 Trace 上输入 ≥8K 且同一标称窗口所见 ≥4K 前缀只有工具 218/5,121、聊天 0/5,412。时间戳约按三秒成桶，缺恢复就绪、KV 驻留和 HBM 实测。ECPrefix 官方全文和代码、Holemiss CUDA 仍 **BLOCKED**。vLLM 的 Holemiss 混批草案有 B300 实验，CacheFlow v2 已覆盖 token、层与 GPU 的批感知 I/O 协同。历史仿真未达到门槛，保留原 15% 误差和 80% 排序一致性准入条件。 [稀疏回放](REPLAY_OPTIMIZATION.md) · [渐进机制](MECHANISM_ANALYSIS.md) · [数值门禁](NUMERICAL_STABILITY.md) · [研究分支](BRANCH_EVALUATION.md) · [CacheFlow v2](https://arxiv.org/html/2604.25080v2) · [Holemiss 草案](https://github.com/vllm-project/vllm/pull/70627)

Phase 2.5 对去 clone、持久 TCP 和旧固定 Hybrid 的实现级负面结论仍有效。把它推广至全部批量回放和延迟绑定过早。优先在同一 paged 路径测 C 的混跑收益，A 只保留能识别 Parity 作用的窄验证。

## 质量与实测资源

独立历史之外的三个真实文本开发任务各跑三组，1.7B、14B 共 18 个文档组模型配对。Query-Hole 相对匹配 Full Hit 整段一致分别为 5/9、7/9，Qasper、检索小样本得分与同模型参考持平，QMSum 得分有差异。QMSum 分组不足以满足封存测试规模，质量非劣效仍未验证。2K 形状异常在两个后端均可重现，切换 dummy 位置不会改变误差，FP32 让最大误差降至约 1.3e−4，但 width 128 的恢复中位耗时从 24.02 ms 增至 42.25 ms。相较独立单请求回放的误差和保留 KV 一致性均已核对。具体归约或投影的归因与低开销在线缓解仍待验证。 [数值与质量汇总](results/phase3a/processed/a100-controls.json)

单 A100 串行运行 10 个完成的 GPU 进程，启动器墙钟合计 1,178.057 s（19 分 38 秒），其中首轮 244.54 s、配对续跑 526.72 s、匹配批量 36.76 s。CUDA allocator 的最大实测峰值为 14B 质量运行 29.42 GiB。启动器墙钟包含初始化、CPU、等待和 GPU 工作。批量及分层各自报告 CUDA Event，整轮未汇总 GPU 活跃核时。启动器失败一次（127，缺少外部 time），更换到 Bash time 后保留并完成后续十次运行。末次回归复跑 10/10 通过。

实验代码分别固定在 `b9d555b`、`08de3c6`、`c9b9aee` 和 `5cd70d2`。本地和实验机保存原始 JSONL、完整命令、日志、PID、随机种子和退出状态。公开工作分支 `phase3a` 仅发布源码、汇总和数据哈希。历史 `phase2` 和 `phase2.5` 的归档及失败样本保留。 [原始哈希清单](results/phase3a/a100-raw.sha256) · [复现](REPRODUCE.md) · [批量图](results/phase3a/figures/a100-replay.png)
