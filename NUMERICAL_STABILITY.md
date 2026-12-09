# Phase 3A 数值稳定性

## 三个门禁

- **A 数据恢复。** 原片和解码结果必须满足固定模型/KV 身份、版本、布局、长度和 SHA-256。任何重算结果都只进入请求私有状态。
- **B 计算正确性。** 同上下文、相同 RoPE 和绝对位置、逐行因果 Mask、保留 KV 不变、当前层使用本层新算的缺失 K/V。回放后使用同一个匹配 Decode 路径，记录逐层误差、同历史 KL、ΔNLL 和首次自由输出分叉。
- **C 确定性与质量。** 旧 Deterministic Track 原样保留。Qwen3-14B SDPA 的历史自由生成 0/8 仍判失败；匹配首步 margin 0.03125，误差上界的两倍 0.25。普通 chunk 和 Eager 也可能改变分叉位置。这个现象支持形状与数值精度诊断。 [Phase 2.5 正确性](CORRECTNESS.md)

## Quality-Preserving Track 预注册

首轮以 Qasper QA、LongBench passage retrieval_en、MultiNews 或 QMSum 会话为三个独立类别。以文档/会话 ID 分组，排除 Phase 2 与 2.5 已出现的 ID。对剩余 ID 按 `SHA256("phase3a-quality-417:" + dataset + ":" + doc_id)`排序，首批每类 60 个组；前 20 用于开发，后 40 作为封存的首轮测试。1.7B 与可用的 4B/8B 使用相同文档，14B 可作补充。使用各数据集指定指标并归一化到 [0,1]。每个类别和模型独立要求 Query-Hole 相对 matched Full Hit 和 Full Prefill 的配对质量差，其双侧 95% 文档簇 bootstrap 下端均不低于 −0.02。Chunked Prefill（固定 256）提供普通路径自然波动参照，不能授权测试后改阈值。最大输出 128 token，输出策略、模板和采样固定，同时报告自由生成一致率、首次分叉、KL 和实际失败。样本若不足以给出下界，判未通过证据门禁，保留不确定性。尚未在独立真实文本测试集执行。

固定填充只是形状对照。改变 Query 宽度不会还原原始 Prefill 的具体量化和归约。BlockLock 约束受保护请求所见几何，Vosti 约束整个引擎的内核及 KV 前缀合约。Phase 3A 的本地填充不具有这两个系统保证。 [BlockLock](https://arxiv.org/abs/2611.06977) · [Vosti](https://arxiv.org/abs/2609.38981) · [LLM-42](https://github.com/microsoft/llm-42)

## 本轮真实权重 CPU 诊断

Qwen3-1.7B BF16 固定 checkpoint 清单 SHA-256 为 `f31ac250cc2c427f65250bf2785235a57cb3000fb2bf3193b669913d37f90bf4`。CPU 运行使用 seed 4096 派生的 256-token 合成 prompt，中央 16-token 洞，按同一缓存的 matched Decode 比较 8 个输出步。各宽度重复 5 次。所有宽度的最大逐层相对 L2 为 0.01756，KL 为 0.000990，ΔNLL 为 0.01619，同历史和自由输出均为 8/8，未出现分叉。填充 16/32/64/128 的 CPU 恢复中位耗时分别为 1.02/1.73/3.08/6.90 秒。本样本中填充没有可见质量改善，且代价上升。该结果只覆盖一个已固定的 CPU 样本，可作数值与复杂度对照；GPU 形状敏感性、跨样本高风险预测、局部高精度及 14B 严格门限仍未解决。 [可复算汇总](results/phase3a/processed/summary.json)
