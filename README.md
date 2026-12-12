# CodedKV-Read

Recomputation-Aware Coded Reads for Distributed LLM Prefix Caching

第二阶段提供可审计的读取、编码及同上下文选择性重算基准。先看 [BASELINES.md](BASELINES.md) 的门禁和结果，然后按 [REPRODUCE.md](REPRODUCE.md) 从固定配置重跑。基准口径与工作负载见 [BENCHMARKS.md](BENCHMARKS.md)，软硬件版本见 [ENVIRONMENT.md](ENVIRONMENT.md)。[LITERATURE.md](LITERATURE.md) 汇总研究证据，[LOG.md](LOG.md) 保存失败与决策，[IDEAS.md](IDEAS.md) 保存原研究设计。

Phase 2.5 的数值诊断、基线优化、实体联合实验与研究取舍见 [阶段报告](PHASE2_5_REPORT.md)。

Phase 3A 的恢复延迟绑定、A100 批量与分层实测、独立研究决策见 [阶段报告](PHASE3A_REPORT.md)。

Phase 3B 的页式 Ragged、数值机制与 Parity 增量见 [阶段报告](PHASE3B_REPORT.md)。


## Phase 3C

阶段为PARTIAL：新增匹配几何控制、跨模型诊断、固定页池成本、Profiler和容量曲线；未宣称生产Goodput或回放特有误差理论。请先读[阶段报告](PHASE3C_REPORT.md)和[论文准备](PAPER_READINESS.md)。候选项目记录在research/，模型与原始文本不公开。历史分支与封存测试保留。


本worktree是ReplayStability候选研究记录，已与CodedKV-Read主工作树隔离。PAPER_PLAN.md规定当前范围；src/configs/results继承相同可审计代码。不是已完成新论文系统。

## Phase 3D（2026-12-11）

决定性机制、A100原生分页恢复和同Forward混跑的实际结果见[PHASE3D_REPORT.md](PHASE3D_REPORT.md)。当前PARTIAL：成熟基线已有实质进展，但新策略、独立数值机制及竞争性编码收益尚未确立。原始敏感日志仅本地/服务器保留，公开派生数据及SHA见results/phase3d/processed。三个候选论文计划在research/中，等待审核，不自动进入完整系统开发。


Phase 3E的实际完成范围、限定反证和外部阻碍见[PHASE3E_REPORT.md](PHASE3E_REPORT.md)。实证候选和主张审计位于[research/EmpiricalKVRecovery](research/EmpiricalKVRecovery/PAPER_PLAN.md)。没有新恢复策略Goodput或新混批质量通过的结论。
