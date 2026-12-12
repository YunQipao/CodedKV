# 证据矩阵

| ID | 可复核源 | 性质与配置 | 支持 | 不支持 |
|---|---|---|---|---|
| H2 | phase2/0770247 BASELINES | HF/ISA-L/loopback，初代实现 | 正确性参考、历史开销 | 成熟引擎收益 |
| H25 | e32fc9a PHASE2_5_REPORT | 真实 KV 联合物理路径 | clone、校验与资源竞争 | 新算法成立 |
| H3A | 677815a LATE_BINDING、results/phase3a | 实体迟到绑定 | 原片比 Parity 更常有用的受限样本 | 生产发生频率 |
| H3B | d386c01 QUALITY_VALIDATION | 240 个冻结模型文档组 | 旧单洞非劣效 | 新多洞/混批方法质量 |
| H3C | 4c0d33a EXECUTION_COST | Eager 页式原型 | 局部平台线索 | 普遍硬件定律 |
| D-G | d1dd638 results/phase3d/processed/graph.csv | 两模型固定计划 Graph/Eager | 原型因素可改变成本判断 | 连续服务 Graph 新算法 |
| D-N | 同提交 NUMERICAL_STABILITY | 相同选中集合普通 Chunk 控制 | Replay 独有大异常主张不成立 | 所有数值风险消失 |
| D-E | 同提交 physical.csv，原始 elimination* | HF+Dense 完整路径、少量重复 | 消除 Forward 不保证净收益 | 与 native 局部计时拼接后的收益 |
| D-C | 同提交 capacity.csv | CPU 全前缀字节账本、432 格 | 比较口径改变覆盖 | Goodput/生产故障频率 |
| D-S | 同提交 serving.csv | 正常 native 开放环1296请求 | 历史含日志配置容量 | 恢复策略收益 |
| E-L | results/phase3e/raw/logging | 100 CPU 上原函数隔离27格 | 每调用日志构造代价 | 正式 serving 加速 |
| E-S | results/phase3e/raw/native17-* | 真 TCP、验签、私有 native 页、同卡干扰 | 接受/放弃迟到数据的功能 | 独立策略 Goodput 或质量 NI |
| E-B | processed/physical-bounds.csv | 对 D-E 的配对条件敏感性分析 | 优化预算及缺失测量 | 新真实系统时间 |
| E-C | raw/protection-screen 等 | CPU 完整链、四主要方法3匹配布局，624格（含48格旧半对象复制）、LRU/LFU/GDS/热度代理 | 空间机会成本筛查 | 实测 GPU、真实 lifecycle |

旧 raw 数据不改，新增更正/重分析分别生成。新结果未结束时不把计划样本写成实际完成。私有 raw 的公开替代为派生 CSV、哈希、运行参数及统计脚本。

续审审计：17次原生功能短输出匹配，只有9次具备完整缺页NaN毒化/有限值检查；已归档新增raw中没有已有Decode与恢复同Forward的记录，旧3D的混跑资格独立保留。实际采用77MiB/接收210MiB不代表生产利用率或完整迟到时间线。新增protection-paired.csv有144组、每组3个匹配布局，min/max为布局范围，不是总体CI。


恢复后审计更新：E-S现有22次目标短输出匹配，14次严格毒化检查，5次明确已有Decode同Forward；对应入页采用112MiB、接收280MiB，仅此fixture。E-S共享GPU时间仍不做性能。新增E-LS：raw/serving-paired-resume，固定dec4556源码与冻结3种子，18格、864个正常offered全部完成，完整日志on/off配对；支持日志影响及本配置容量校准，不支持新恢复策略、生产需求或质量NI。432对有3对普通Greedy漂移，完整回报而不作新理论。
