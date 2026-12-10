# Phase 3B 质量验证

## 冻结的替代协议

Phase 3A 的 Deterministic Track 与 Quality-Preserving Track 保持独立。Qasper、Passage Retrieval 的原数据、历史排除和前 20 开发 / 后 40 封存组保持不变。QMSum 的 30 个合格上下文不足以支持原 60 组方案，该路线保留为未完成。Phase 3A 的 18 个开发样本保留。

替代任务沿用 Phase 3A 预先列出的 MultiNews。选择作者公开分发的 HF `alexfabbri/multi_news` pin `38cb206959a2cca3aa49858914fba76258a3dcaf` 的 test.src.cleaned 与 test.tgt，各行严格配对。仅用于项目非商业研究。每个源文档按 `|||||` 分隔，空白标准化后计 SHA-256。任意两个样本共享任一篇文章时并入同一个连通分组，选择组内最小原始行号为代表。按 `SHA256("phase3b-quality-417:multi_news:" + group_sha256)` 排序，前 20 组为开发，后 40 为封存。独立报告每个模型与任务，对 Full Hit 及 Full Prefill 的配对文档簇双侧 95% bootstrap 下界须分别达到 −0.02。沿用 4,096 token 输入上限、Greedy 最多 128 输出、相同的 HF 模型快照、256-token Chunked Prefill 和同源回放。MultiNews 打分用 LongBench 的 ROUGE-L F（`rouge==1.0.1`），不在评估后修改阈值。公开仓库只保留协议、匹配数量与哈希。 [作者数据](https://huggingface.co/datasets/alexfabbri/multi_news/tree/38cb206959a2cca3aa49858914fba76258a3dcaf) · [使用条款](https://github.com/Alex-Fabbri/Multi-News/blob/master/LICENSE.txt)

源数据需逐行严格对齐。数据完整性核验发现 0 基行 4736 的源文本为空，参考摘要存在。该行在生成分组前登记并排除，保留原行号。此修正先于任何模型评分。
