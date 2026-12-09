# CodedKV-Read 基线与实测
## Baseline list

2026-12-09 锁定五项核心基线，按下表记录论文复现状态。代理仅能验证共有机制。结果、代码版本和状态按实际测试追加。

| 核心基线 | 状态 | 来源、选择依据与适配 |
|---|---|---|
| ECPrefix | Blocked | [DAC 2026](https://doi.org/10.1145/3770743.3804204)；[会议摘要](https://63dac.conference-program.com/presentation/?id=RESEARCH1632&sess=sess140)与[作者实验室](https://storage.hust.edu.cn/info/1014/2001.htm)公开了热点对象、Adaptive Striping 和 Pipelined Reading 的存在。正式实验模型、布局、选择条件及实现 Commit 均待核实。它最接近本文的正常编码读取，也是结论的主要外部有效性门禁。 |
| EC-Cache | Inspired | [OSDI 2016 正文](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/rashmi)；保留 Any-k、late binding 的方法学对照价值。首轮仅用单机对象读取代理验证超额读取及规避慢节点，未取得正式原型 Commit。对照近期 ECPrefix。 |
| Cake | Inspired | [ICML 2025 正文和附录 B](https://proceedings.mlr.press/v267/jin25d.html)；原文基于 vLLM 0.6.2、LMCache 0.1.4，在 A100 80GB/H100 上运行长上下文，前向计算从前到后，加载从后到前并会合。独立作者代码版本未找到。若仅实现双向并行机制而未适配原引擎调度，保留 Inspired。近期对照 CacheSched。 |
| Holemiss | Blocked | [核心 RFC](https://github.com/vllm-project/vllm/issues/65172)；[#68377](https://github.com/vllm-project/vllm/pull/68377) Open、[#70627](https://github.com/vllm-project/vllm/pull/70627) Draft、[#71827](https://github.com/vllm-project/vllm/pull/71827) Open。研究提交候选 `20d65ec712faee98f6755bc840605ad285c73085`；运行前须核定连接器、worker 及版本范围。 |
| Mooncake Store | Blocked | [FAST 2025](https://www.usenix.org/conference/fast25/presentation/qin) / [官方仓库](https://github.com/kvcache-ai/Mooncake)；实际缓存路径与生产 trace 来源，正式 P/D 平台、Store 吞吐与本文单机模型计时分开。具体可运行发行版待环境核实。LMCache 作为可替换的连接器来源。 |

| 强制对照 / 参考 | 复现状态 | 正常入口与边界 |
|---|---|---|
| No Cache、Full Cache Hit、Prefix-Only Reuse、Ideal Read | Reimplemented | 同一 Transformers 模型和输入；Full hit 使用驻留 KV，Ideal Read 为零传输时间参考。 |
| Direct Read、Selective Replication | Reimplemented | 从同一存储接口读原始对象；同预算执行热点复制后比较。 |
| Uniform EC (XOR/RS) | Adapted | 使用 Intel ISA-L C 内核，等大条带、系统码、原始字节和版本校验。 |
| Query-Hole Only | Inspired | 基于 [#25950](https://github.com/vllm-project/vllm/issues/25950) 在 HF 中实现原位置、全层、同上下文选择性重算。与 vLLM Holemiss 分开。 |
| ECPrefix + Holemiss | Blocked | 受两个上游复现门禁约束；若完成固定阈值 Any-k + Query-Hole，单独标记 Inspired。阈值在校准集固定，超时仍传输的数据计费。 |
| GhostServe | Blocked | [MLSys 2026](https://proceedings.mlsys.org/paper_files/paper/2026/hash/d99e8e80a6c41e148db686918dd7eab3-Abstract-Conference.html) / [artifact](https://github.com/project-ghostserve/26mlsys-AE-GhostServe)，主要口径为 TP GPU 故障恢复，论文 8×H200，单卡正常缓存读取场景无法公平直接比较。 |

复现状态描述实现来源。是否实际运行、是否通过、配置和样本见后续结果，无记录的条目均未验证。
