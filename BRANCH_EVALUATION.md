# 研究分支与准入

| 方向 | 状态 | 观察与独立立项条件 |
|---|---|---|
| A 恢复延迟绑定与原 CodedKV-Read | **CONDITIONAL GO** | 真正减少了 GPU 工作，证据最强的是无编码的原片 late。带 Parity 的 late 在七个已测场景均落后于纯 late，当前固定布局及 Hedge 组合到此停止扩大。只有找到真实负载中经常出现的情况，使及时 Parity 能避开纯 late 仍需要的重算或保住严格质量 SLO，才值得扩大主线。须保留 EC-Cache、优化复制、优化 Hedge 和无编码 late 双重对照。 |
| B 计算消费顺序与渐进恢复 | **EXPLORE** | A100 已测到局部 H2D 重叠，常规层组预取已有 Cake、DroidSpeak 和 CacheFlow。潜在区别是实际消费 deadline 之前分层的同上下文无损补片与因果回放。只有比同粒度预取、同字节数的强基线更好才立项。需至少一张 A100 和真实后端事件。 |
| C 高效 Query-Hole | **CONDITIONAL GO**（机制验证） | 真实权重下同路径整批显著缩短 8K/16K 独立回放。研究价值取决于服务中的普通请求 TPOT、受影响请求尾延迟和质量。Holemiss 已有稀有及密集故障的混批对照，风险较高。下一步应测相同 paged 路径上的混合调度和长共享 KV HBM 流量，需单卡和稳定的生产可比实现。独立论文证据仍不足。 |
| D 低开销编码读取 | **EXPLORE** | 同预算热点复制在部分重负载落后，但同轮的无编码 late 更强。普通 Hedge、持久连接和流式纠删码已有成熟先例。需要真实容量压力、匹配故障保证的三复制、网络拥塞与分段开销证据，才能判断消费者反馈是否带来新收益。 |
| E 选择性回放数值漂移 | **EXPLORE** | 旧 14B 随机样本的 near-tie 和形状敏感性仍成立，新 2K 诊断出现宽度相关的逐层异常。独立科学问题是这种结构是否能预测真实文本风险，并用低开销缓解；必须与同历史的普通 Prefill/Decode、Chunked Prefill 以及现有确定性内核比较。 |
| ECPrefix 官方 / Holemiss CUDA | **BLOCKED** | ECPrefix 官方全文与仓库尚缺，Holemiss 的公开 CUDA 草案主要用 B300。固定条带代理与 Qwen 参考实现只作为本地对照。 |

Phase 2.5 的去 clone、持久 TCP 和旧固定 Hybrid 未建立独立论文价值，仍是有效的实现级结论。将其扩展到全部稀疏批处理或全部延迟绑定过早。本轮建议优先做 C 的 paged/mixed 验证，A 只保留能识别 Parity 独立作用的窄实验。B 与 D 的延伸要能排除已有工作已解决的部分。阶段尚无满足独立立项门禁的方向。 [CacheFlow](https://arxiv.org/html/2604.25080v2) · [Holemiss batching](https://github.com/vllm-project/vllm/pull/70627) · [BlockLock](https://arxiv.org/abs/2611.06977)
