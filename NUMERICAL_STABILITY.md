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

## A100 合成 shape 复测

真实 Qwen3-1.7B BF16，2K 与 8K 两个固定样本，16-token 中洞，同一原始缓存和 Decode。8K 的四种 width 16/32/64/128 均 8/8 同历史与自由输出一致，重算中位 29.44/29.78/31.21/32.02 ms。2K 的四种宽度也都 8/8，但 width 32 和 128 的最大逐层 KV 相对 L2 分别达到 0.4153 和 0.3209。width 16、64 约 0.019。这个 Level B 异常不能由短输出相同抵消。该数据保留为反例，需用不同 kernel 和填充布局定位后才考虑固定宽度稳定化。 [对照汇总](results/phase3a/processed/a100-controls.json)

## 真实文本开发集

从预注册排序的前 20 个开发组中按序取 3 个 / 任务，排除历史 Phase 2 和 Phase 2.5 使用的样本组。Full Prefill、同原缓存 Full Hit、256 chunk 和 Query-Hole 使用一样的输入、截断、最多 128 token 输出和 Greedy 解码。同历史 KL 用 Full Prefill 的 teacher-forcing 输入轨迹，以相同词表与时间位置计算。QMSum 共 35 个独立上下文，排除 5 个历史组后只余 30。按预注册前 20 作开发时，剩余 10 个组无法支撑 40 组正式测试。没有调整预注册门禁，保留预留组。已验证的本地 LongBench 归档没有 MultiNews，需要另找可合法使用并锁定版本的数据。

| 1.7B 开发集 | Full Prefill / Full Hit / Chunked / Query-Hole 平均任务分 | Query-Hole 与 Full Hit 整段一致 | Query-Hole 对 Full Hit KL |
|---|---:|---:|---:|
| Qasper | .3333 / .3333 / .3333 / .3333 | 3/3 | 1.82e−8 |
| Passage retrieval EN | .5556 / .5556 / .5556 / .5556 | 1/3 | .000879 |
| QMSum | .1597 / .1582 / .1806 / .1563 | 1/3 | .000944 |

1.7B 的 9 条全部完成，Query-Hole 相对 Full Hit 整段一致 5/9，相对 Full Prefill 为 4/9。256 Chunk 相对 Full Hit 也是 5/9。任务分近似与自由生成的确定性属于不同观察。每类三条开发样本不足以计算预注册非劣效证据，独立测试保持封存。

| 14B 开发集 | Full Prefill / Full Hit / Chunked / Query-Hole 平均任务分 | Query-Hole 与 Full Hit 整段一致 | Query-Hole 对 Full Hit KL |
|---|---:|---:|---:|
| Qasper | .3333 / .3333 / .3333 / .3333 | 3/3 | .0000674 |
| Passage retrieval EN | .6667 / .6667 / .6667 / .6667 | 3/3 | .001133 |
| QMSum | .1882 / .1942 / .2081 / .1858 | 1/3 | .000773 |

14B 使用同样 9 组文本，全部完成。Query-Hole 对 Full Hit 与 Full Prefill 均为 7/9 整段一致。QMSum 内 Query-Hole 对 Full Hit 的两个首次分叉出现在从零计的第 21、28 步，256 Chunk 对 Full Hit 的三条均分叉。最早的一条说明回放可在普通 Full Hit 轨迹上引入额外误差。当前样本量无法估计质量非劣效或漂移频率。14B BF16 的模型文件清单 SHA-256 为 `14c2b9c2ecd585a33991c0e968dfc59a71593110456d81be54115dd8a643f240`，该次峰值 allocated 29.42 GiB，脚本墙钟 136.59 s。 [可复算质量汇总](results/phase3a/processed/a100-controls.json)

## 2K 异常定位与精度对照

锁定原 seed 6144 的输入、绝对位置 1024–1039、原注意力 Mask、同后端 Full Prefill 和同源单请求回放。BF16 SDPA 的 width 32/128 在三次重复中重现 .4153/.3209 的最大逐层 L2。首个超过 .05 的误差均在零基第 10 层 V，参考范数约 95.73。最大绝对误差达 29.31/22.56，分别相对独立单回放也达 .4068/.3124。两种 dummy 位置与 token 的变更产生相同结果，未被选中的 KV 逐字节不变。相同输入的 Eager 仍有 shape 效应，width 128 最大相对 L2 增至 .4639。强制 BF16 SDPA Math 的 width 32/128 降至 .0919/.1077，仍高于 0.05 的匹配试验筛选线。

小模型全路径 FP32（转换保存在 checkpoint 中的权重）把 width 32/128 最大相对 L2 降至 1.19e−4/1.32e−4。对应恢复中位约 26.62/42.25 ms，自动 SDPA BF16 约 24.34/24.02 ms，峰值 allocated 约 8.24 GiB 对 4.12 GiB。该组合证明误差受计算形状、后端与算术精度影响，仍未定位到某个独立算子，也没有证实低开销的在线选择规则。两个宽度下的所有短输出保持 8/8，2K 漂移保留为实际数值反例，旧 14B 门禁也保持。 [逐层复算汇总](results/phase3a/processed/a100-controls.json)
