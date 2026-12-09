# CodedKV-Read 科研日志

## Day 1 — 2026-12-09

**选题与目标**：用户确认课题一，EC-Cache/ECPrefix 与 Query-Hole 联合正常读取，目标 INFOCOM、HPDC、FAST、NSDI；资源 2–4×20GB 可用 4090 或 1×40GB A100。仅文献调研、研究方案与实验准备。未编写任何实验代码，未训练模型、安装依赖或执行实验。

### 继承与核查

- 已读取当前对话挂载的上一轮 `LOG.md`，其第 2 节 E03（EC-Cache）、E05（Query-Hole）、E01（GhostServe）及第 4 节“普通 parity 读负载均衡已覆盖”。本项目仅继承这些直接相关内容，保持独立；原文件未修改。
- 更新：确认 DAC 2026 ECPrefix 的官方摘要及作者实验室记录，已经覆盖热点编码、自适应条带和 pipeline。全文 DOI 访问失败、官方仓库未找到；此为高风险阻断证据。
- 查到 ICML 2025 Cake 正文 §4 与 §5.1：已实现 compute/load 双向调度，已知后部 token 计算更贵。不得声称普通 read/recompute 联合为新。
- 重新查阅 vLLM RFC #25950、Holemiss #65172、APC 文档；继承上轮 2026-12-07 GitHub 开发者实验快照。选择性 replay 可行性初步成立，生产通用性及字节一致性不成立；仍需固定 CUDA 研究提交和基线复现。
- 查到 COAR（ICDCS'26）、CacheGen、Bidaw、SYMPHONY、CacheSlide、GhostServe 以及真实 Mooncake traces 等；记录在 LITERATURE.md。当前核心文献 21 项，附 RFC、文档与工程资料；未穷尽全文/代码。

### 决策

1. 保留课题，限定同模型、同上下文、可信非连续缓存；运行时选直接读、精确 EC、native replay 的联合计划。固定等保护编码布局，以便与课题二独立；不将旧 parity 与新 replay bytes 混合。
2. 普通 systematic MDS 不足 k 行不能恢复未到达的系统符号；可用原始数据与多个 stripe 的差异提供研究空间。必须显式 row-span 验证，不能用计算补齐 rank。
3. 必须对比 ECPrefix、EC-Cache、Cake-like、Holemiss、直接拼接、同预算热点复制及 oracle；ECPrefix 未获得正文前用 inspired 标记，不虚构代码或数字。
4. 决策 CONDITIONAL GO，仅准备 A0→A1→A2→A3。离线上界无明显收益就停止复杂方法开发，仍保留项目与负结果。门禁已在 IDEAS.md 预注册建议，非实测。
5. 容器 PDF 下载尝试 DNS 失败；papers/ 保存论文入口及证据笔记，后续取合法全文。未修改原文件、未上传远端仓库。

### 待用户审核后才执行

- 获取 ECPrefix 全文、代码；确认 Holemiss 当前 CUDA 可复现组合及实际版本，固定依赖。
- 单 GPU 正确性/版本/late write 测试，profile replay/EC/IO；用 trace 和校准网络做 oracle，先证伪再开发。
- 记录现有机器是否跨节点、可用 CPU DRAM/SSD/NIC；若无真实机间网络，不宣称 RDMA/生产级结果。

**当前状态：第一阶段交付完毕，等待审核；src/configs/results 无实验产物。**

## Phase 2 — 2026-12-09

- 检查本地原始目录，只有三份研究文档和四个占位 README，未发现 Git 历史、PDF 或已有实验产物。GitHub API 显示指定公开仓库为空。服务器的父目录由多个项目共享，建立隔离的 CodedKV 子目录。
- 在任何基线实验前锁定 BASELINES.md 的五项核心基线及强制对照。优先使用服务器已有的标准全注意力权重，首轮采用单卡 BF16。原始 IDEAS.md 方案保留。
