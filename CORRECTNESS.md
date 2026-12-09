# Phase 2.5 正确性诊断

## 保留的失败与配对参考

Phase 2 的 Qwen3-14B 失败原样保存。输入在 CPU 上按 seed 4096+1024 生成，完整 token ID、8 个生成步的完整 logits、每步 Top-5 与归一化指标有独立实验记录。洞首地址 512，16 token，参与恢复的 KV 来自完全相同的前缀、位置与权重内容版本。

此次比较中，完整 Prefill 作为跨路径参考，使用同一原始 prefix KV 的逐 token Decode 作为路径匹配参考。Full Prefill 重复、Prefix-Only、256-token chunked Prefill，以及前部、中部、后部和两个非连续洞均单独记录。每次 logits 比较使用完整 Prefill 的 token 历史；自由生成则另外计算首次分叉。设参考 Top1 与 Top2 margin 为 m，同历史的完整词表无穷范数误差为 ε。只有 m ≤ 2ε 时 Top1 才可能改变，证据以每个生成步的实际 logits 计算。位级相等使用完整 logits 向量判断。

BF16 的 SDPA 与 Eager 跑 14B；1.7B 做 BF16 和 FP32 控制，无完整 FP32 14B 权重加载。各层 K、V 分开计算误差，历史中间洞同时比较每层 hidden 与 attention 输出。门限沿用 Phase 2，样本可另通过匹配参考或任务得分解释，但保留原门限判决。真实文本使用 LongBench 的 Qasper、Passage Retrieval EN 与 QMSum 的固定划分。

## 实现语义

V0 每次复制并初始化全部层的私有 KV，显式清除洞位置，使用绝对因果 mask 完成覆盖。V1 使用相同模型参数与 mask，仅借用工作区并写选中的私有位置；离开作用域后恢复污染行，CUDA Event 保护跨 stream 复用。借用相互排斥，原始共享缓存只读。模型端 exact EC 路径从实际读取的已验证 bytes 恢复，重算数据留在私有工作区。

完整证据请见 [数值比较](results/phase2_5/processed/drift.csv)、[逐层误差](results/phase2_5/processed/layers.csv) 和 [文本质量](results/phase2_5/processed/quality.csv)。完整 logits NPZ 保存在实验私有目录。

## 14B 历史异常的复现结果

| 对照 | 自由一致 | 同历史 Top1 一致 | 首次分叉（从 1 计） |
|---|---:|---:|---:|
| 14B SDPA，完整 Prefill 重复 | 8/8 | 8/8 | — |
| 14B SDPA，匹配正常 Decode vs. 完整 Prefill | 8/8 | 8/8 | — |
| 14B SDPA，16 token 中间洞 vs. 匹配 Decode | 0/8 | 7/8 | 1 |
| 14B Eager，16 token 中间洞 vs. 匹配 Decode | 1/8 | 7/8 | 2 |
| 14B Eager，256-token 分块 Prefill vs. 匹配 Decode | 1/8 | 7/8 | 2 |
| 1.7B FP32，16 token 中间洞 vs. 匹配 Decode | 8/8 | 8/8 | — |

同一历史 SDPA 输入的第一步，完整 Prefill 前两名打平，正常匹配 Decode 的 margin 为 0.03125，原始 greedy ID 为 198。重算后的最大 logit 差为 0.125，ID 变为 871。每个同历史比较都满足 margin 条件，未出现 m > 2ε 时反转。14B SDPA 的 layer 0 K/V 误差已分别达到 6.77e-5、1.79e-4；第 13 层分别为 0.00771/0.01409。1.7B 同一中间洞从 BF16 的 pooled L2 0.01156 降到 FP32 的 1.69e-6，匹配路径首步 logit 最大差 5.72e-6。

证据支持 **执行形状引起的 BF16 数值漂移 + 近 tie + 自回归放大**。原异常在匹配 Decode 下重现，故普通无缓存/缓存路径的差异只是一项背景因素；这个样本还有回放本身的增量扰动。Eager 和普通分块也可诱发近 tie 分叉。错误 Position、mask 或 cache 污染仍由负对照监测，当前证据未将首个误差归因到某个唯一算子。14B 严格 Greedy 门限仍不通过；FP32 对照只验证了 1.7B。

## 真实文本扩展

两个模型各测试 36 条 held-out 文档，三类各 12 条。Qwen3-1.7B 的 Query-Hole 与 Full Prefill 自由生成完全一致 28/36，与匹配全命中一致 31/36；Qwen3-14B 分别为 35/36、34/36。两种模型上 Qasper 的平均 F1 与检索分数未变化。QMSum 的 ROUGE-L 由 0.1180 到 0.1205（1.7B），由 0.0963 到 0.0943（14B）。这些有限文档和最多 16 token 的诊断有实际质量证据，不能覆盖长回答或作严格确定性承诺。
