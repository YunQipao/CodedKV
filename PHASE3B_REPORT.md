# CodedKV-Read Phase 3B

**状态 PARTIAL。建议优先做生产可比的 SparseReplay 验证，保留原 CodedKV-Read 在真实原片缺失场景的窄验证。** 原生分页路径在 A100 上明显缩短同上下文异宽回放。额外的动态预算没有稳定超过普通 admission 更新加批量。在两种模型的封存质量任务上，分页单洞恢复通过预注册的非劣效门槛。严格输出一致和多个独立回放形状仍有失败。

## A · 分页、动态缩减与混跑

- 16K BF16、四路异宽的有效 Query 是 144，Padding 执行 256。A100 中位为 Dense Padding 91.91 ms、FA2 Gather Ragged 100.33 ms、FA2 Paged Ragged **33.38 ms**。8K 的合格 Paged 路径为 57.63 ms，对 Padding 138.88 ms。16K 的准备中位由 Gather 18.94 ms 降至 Paged 2.24 ms，两个 Ragged 都执行 144 个位置。16K 用 Paged 把 144 Query 减至 36 后，墙钟仍为 33.24 ms，限定了只用 Query 计数估算收益的适用面。
- 8K 的等宽、缩减和靠后布局存在短输出分叉，16K 等宽最大逐层 KV 相对 L2 为 .0712，失败保留。NaN 缺页负对照验证未依赖旧缺失内容，原始共享页逐位保留。真实 HBM、SM occupancy 和 Tensor Core 指标仍无可用数据，Nsight Compute 尝试超时且采到零内核。
- 4K A100 混跑每策略 32 个请求，每次生成 32 token，两种 offered 速率。较高负载固定批、简单 admission、动态预算的 Goodput 分别 **.355/.360/.316 请求/s**，后两者都把 288 Query 降至 216。低 offered 率三者均 7/32 达 SLO，后两者同样把 128 降至 72。高负载零恢复配对中，普通 TPOT 中位未上升，普通 TTFT 却推迟约 0.78–1.11 s。低负载的零恢复对照异常变慢并超时，不能用于归因。混跑仍为单 worker、交错前向与注入到达。 [分页](SPARSE_REPLAY.md) · [分页图](results/phase3b/figures/paged.png) · [动态队列](DYNAMIC_REPLAY.md) · [混跑](MIXED_SERVING.md)

## B · 误差放大与质量

- A100 重现历史 2K 最大逐层相对误差 .4153/.3209。第 0 层有小差异，第 10 层 V 是明显放大位置。相同激活喂不同 GEMM 形状，或固定 Q/K/V 后单独更换 Attention shape，都无法产生相近规模的误差。将第 8 层输入离线换成匹配参考，将误差降至 .0144/.0149（相对单回放）。这是上游传播的因果证据，尚未唯一定位最初产生差异的算子。
- 前 8 层只算有效 Query，后续再填充，不需要参考激活。原异常样本相对单回放的最坏逐层误差降至 **.0134/.0149**，中位增加 **0.45/0.59 ms**。第二 seed 的一个形状仍可分叉。只在两个 seed 测得，未证实可在生产路径普遍消除异常。
- Qwen3-1.7B 和 14B 各完成 Qasper、英文段落检索、MultiNews 的 40 个封存组，合计 **240 组**。六个模型/任务组合相对两种参考的区间下界均 ≥ −.02。最负下界 −.01132。MultiNews 整段与匹配 Full Hit 一致分别仅 **16/40、15/40**。14B 摘要先触发 1,500 秒限时，30 组完整，随后利用内容及后端门禁接续 10 组。严格确定性门禁与旧失败保留。 [数值](NUMERICAL_MECHANISM.md) · [逐层图](results/phase3b/figures/numerical.png) · [质量](QUALITY_VALIDATION.md)

## C · 纠删码增量价值

- 单片缺失的 CPU/TCP 微基准中，后台校验全量版在 12 ms 内得到 **72/72** 完整条带，绑定中位 **1,201.35→7.07 μs**。条件 Parity 节约 15.5 MiB，但完整条带降至 63/72。
- 8K 真实 BF16、同机 TCP 与实际 GPU admission，单原片缺失时 Parity 独立恢复 **14 个原片**，相对纯原读将回放从 **352 降至 128 token**。原锁内 Hybrid 与后台全量的绑定中位为 **27.86 ms 与 .259 ms**。当前条件版与纯原读同为 **4/16** 达 SLO，正常和单慢场景的纯原读 Goodput 更高。3 ms 条件触发未降低本轮实体大 KV 的接收字节。
- 4 MiB LRU 使用 Mooncake 的真实对象访问顺序与实际编码合成对象。两节点失效时，三个布局平均每 1,200 次 offered 的完整命中为 RS 717、同空间热点复制 382、同两节点容错保证的三复制 717。RS 与三复制最终存留 42 对 21 个对象，未测出更高的命中差异。未运行跨机真实容量加 GPU 服务。 [Parity 值](PARITY_VALUE.md) · [实体 TCP 图](results/phase3b/figures/parity.png)

## 决策和交付

| 方向 | 判定 | 下一步 |
|---|---|---|
| SparseReplay / ElasticReplay | **CONDITIONAL GO** | 优先复现官方生产对照和合格 paged 混跑。仅在真实迟到事件中超越简单 admission 加批处理后再立项。 |
| ReplayStability | **EXPLORE** | 扩展 GPU 放大机制与早层几何干预至多模型、多场景。现有确定性方法的差异和普适性尚需证据。 |
| 原 CodedKV-Read | **CONDITIONAL GO，限目标场景** | 保留真实缺失、容量和同可靠性优势。当前 3 ms 条件版没有稳定服务收益。 |
| 分层动态恢复 | **EXPLORE** | 保留已验证的分层重叠，暂缓扩展到任意运行中取消，优先验证实际层级消费时限。 |

已取得并核对 AsymCache 正式 artifact 与其指定 vLLM commit，未复现作者的 H20/POD 全路径。Holemiss 官方 CUDA 尚未完成部署，ECPrefix 官方正文/代码仍 **BLOCKED**。继续优先一条可与成熟堆栈公平对照的研究支撑线。未建立新的独立仓库。 [AsymCache](https://github.com/PKU-DAIR/AsymCache-Artifact) · [Holemiss PR](https://github.com/vllm-project/vllm/pull/70627) · [独立方向](INDEPENDENT_PROJECTS.md)

A100 模型运行的 16 次启动器累计墙钟 **4,265.1 s（71 分 5 秒）**，含短诊断和续跑启动间约 18 秒重叠，包含初始化、CPU 与等待。最高 CUDA allocated **29.47 GiB**。另有 160 秒的 Nsight 超时采集，未计入该墙钟。13 项回归测试通过。私有本地和服务器归档中 **23 份原始 JSONL** 已逐项对照 SHA-256。公开分支只包含可发布源代码、自动汇总、图表、复现与哈希，保留 Phase 2、2.5、3A。 [完整指标](results/phase3b/processed/summary.json) · [哈希](results/phase3b/raw.sha256) · [运行状态](results/phase3b/processed/run-inventory.json) · [复现](REPRODUCE.md)
