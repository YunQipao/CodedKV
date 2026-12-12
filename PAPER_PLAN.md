# 选择性回放是否引入额外数值不稳定：受控研究

English: Does Selective KV Replay Introduce Additional Numerical Instability? A Controlled Study.

研究问题：与普通形状/Chunk变化相比，混合原始与恢复KV是否产生额外机制？历史是否积累？候选贡献尚未成立，不能以一个严重seed作为理论或总体风险。

已验证可写入正文：同选中集合/双分母参考；1.7B历史Width32的0.41531与普通Chunk256的0.46718；14B/Mistral开发输入未复现同量级异常；旧洞/未来KV替换不影响合法回放；四输入16轮版本化恢复未出现最终顺序效应。全部原始记录保留。

仅作Motivation：旧早8层控制的局部改善、偏移一个Token后的敏感性、14B自由生成反例。不能支持回放独有误差理论、通用稳定算法、异常总体频率、新多洞/混批质量非劣效或优于LayerCast/BlockLock。

最近竞争：Numerical Instability and Chaos、ME Layer、LayerCast、BlockLock、Vosti、LLM-42、The Illusion of Equivalence；它们覆盖普通数值传播/形状稳定，当前独立创新空间收窄。Request Order Matters的上下文变化不能当作本轮同上下文恢复结论。

可用图表：3B/3C已归档逐层图、3D双参考表和历史曲线数据。决定性缺口：严格幅度/方向匹配的AA/BB/AB/BA干预；模型特定算子归因；成熟稳定方法同质量成本；独立新质量门禁。没有新机制前不扩大历史seed网格。

审稿风险：已知浮点误差重新包装；挑异常样本；KV误差与质量混淆；离线Oracle免费使用。EXPLORE，当前可写方法与负结果，不建议正式投稿。若有新因果机制再评估MLSys/ASPLOS或机制型ML会议，当前可考虑内部技术报告/实证workshop。


## Phase 3E review

Independent numerical algorithm development is paused. No new numerical experiment or quality guarantee is added. Retain the matched Chunk counterexample, repeated-recovery negative result, and sealed-quality boundaries. Support the main empirical study without claiming a replay-specific mechanism. See PHASE3E_REPORT.md.


### Phase 3E恢复后最终边界

恢复连接未触发任何新数值网格。此前封存质量协议未重用；新多洞/混批只有功能门禁，尚无新质量非劣效。独立数值算法和独立投稿继续暂停。
