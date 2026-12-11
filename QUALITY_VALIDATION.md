# Phase 3B 质量验证

## 冻结的替代协议

Phase 3A 的 Deterministic Track 与 Quality-Preserving Track 保持独立。Qasper、Passage Retrieval 的原数据、历史排除和前 20 开发 / 后 40 封存组保持不变。QMSum 的 30 个合格上下文不足以支持原 60 组方案，该路线保留为未完成。Phase 3A 的 18 个开发样本保留。

替代任务沿用 Phase 3A 预先列出的 MultiNews。选择作者公开分发的 HF `alexfabbri/multi_news` pin `38cb206959a2cca3aa49858914fba76258a3dcaf` 的 test.src.cleaned 与 test.tgt，各行严格配对。仅用于项目非商业研究。每个源文档按 `|||||` 分隔，空白标准化后计 SHA-256。任意两个样本共享任一篇文章时并入同一个连通分组，选择组内最小原始行号为代表。按 `SHA256("phase3b-quality-417:multi_news:" + group_sha256)` 排序，前 20 组为开发，后 40 为封存。独立报告每个模型与任务，对 Full Hit 及 Full Prefill 的配对文档簇双侧 95% bootstrap 下界须分别达到 −0.02。沿用 4,096 token 输入上限、Greedy 最多 128 输出、相同的 HF 模型快照、256-token Chunked Prefill 和同源回放。MultiNews 打分用 LongBench 的 ROUGE-L F（`rouge==1.0.1`），不在评估后修改阈值。公开仓库只保留协议、匹配数量与哈希。 [作者数据](https://huggingface.co/datasets/alexfabbri/multi_news/tree/38cb206959a2cca3aa49858914fba76258a3dcaf) · [使用条款](https://github.com/Alex-Fabbri/Multi-News/blob/master/LICENSE.txt)

源数据需逐行严格对齐。数据完整性核验发现 0 基行 4736 的源文本为空，参考摘要存在。该行在生成分组前登记并排除，保留原行号。此修正先于任何模型评分。

MultiNews 合并后共 4,848 个独立文章组，5,622 行中的 1 个无源文本样本按前述流程排除。源文件 68,999,509 字节，目标文件 7,309,099 字节，两地 SHA-256 一致。Qasper 与 Passage Retrieval 排除历史后分别有 137、188 个合格上下文组，三个任务的 sealed preflight 均选定 40 组。完整组内代表和文本保持私有。 [封存计划](results/phase3b/processed/quality-plan.json)

## 封存 Qasper 结果

此处直接测试本项目 FA2 paged 单洞回放，两个模型使用相同 40 个封存文档组合。独立对 Full Hit 与 Full Prefill 的端点相同，均通过 Qasper 的 −0.02 门槛。

| 模型 | 任务分差与 95% CI | 对匹配 Full Hit 的整段输出 |
|---|---|---:|
| Qwen3-1.7B | −.00377，[-.01132, .00000] | 39/40 |
| Qwen3-14B | .00000，[.00000, .00000] | 38/40 |

四条评估路径均生成完成。以上是单任务的任务分非劣效。严格确定性没有通过，普通 256-token Chunked Prefill 与匹配 Full Hit 的整段一致分别是 39/40 和 37/40。

## 封存 Passage Retrieval

两个模型各完成 40 个相互独立的封存组。对 Full Hit 与 Full Prefill 的任务分差均为 0，两个配对 bootstrap 95% 区间均为 [0,0]。Query-Hole 对匹配 Full Hit 的整段输出，1.7B 为 26/40，14B 为 40/40。同一任务同样的得分没有消除 1.7B 的长文本漂移。真实文本覆盖和确定性按模型分别报告。

## 封存 MultiNews

Qwen3-1.7B 完成 40 个独立组。相对匹配 Full Hit 的 ROUGE-L F 差为 −.00110，95% CI [−.00536, .00366]。相对 Full Prefill 差为 −.00136，CI [−.00641, .00391]。两个下界均达到 −.02 门槛。整段与 Full Hit 同样的只有 16/40，说明长摘要的生成路径差异更频繁。这个数据与 Qasper、检索一样只验证 4K 上限、单请求的分页单洞恢复。多洞与服务混批质量需单独评估。

14B 首轮运行 1,500 秒后超时，保留 30 个四臂完整组及一个组的部分输出。续跑核对模型清单、FA2 后端和封存选择后跳过已完成组，剩余 10 组完成。最终 40 个组按组配对一次。相对 Full Hit 的 ROUGE-L F 差为 .00123，95% CI [−.00232,.00520]。相对 Full Prefill 差为 .00055，CI [−.00291,.00393]。两个下界也均达到 −.02。整段与 Full Hit 相同为 15/40，与 Full Prefill 相同为 18/40。

合计两种模型 × 三任务 × 40 组 = 240 组，六个模型与任务的两个参考均通过。最负的置信区间下界为 1.7B Qasper 的 −.01132。严格确定性仍有真实反例。 [全部配对与汇总](results/phase3b/processed/summary.json)

## Phase 3D 使用边界

未再次评测3B封存240组，不改变原非劣效阈值或历史Deterministic Track失败。新增4组Qasper开发诊断与预留20组隔离；没有把它们当正式质量测试。Graph仅证明匹配Eager状态一致，Native MSA先导仅报告生成一致性，均不扩大为新多洞、混跑或数值修复的质量非劣效。
