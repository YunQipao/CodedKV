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

### Phase 2 实际执行与失败记录

- 复用单张 A100 和现有 Qwen3-1.7B/14B。本机无 Qwen3-8B 的完整权重。服务器远端 DNS 对模型源不可用，因此复用已落盘模型，公开 code/data 先在本机下载后传入项目隔离目录。
- 首次 GPU 启动缺 GNU time 退出 127，改用 bash time。隔离 venv 只读引用现有 PyTorch 包目录；移除需 accelerate 的 device_map，改用加载后迁移 cuda。
- 1.7B 的第一轮 1K/4K、Cake 量子复现与缓存 identity/输入内容护栏完成。14B 合成 1K 的自由 greedy 0/8，触发预设门限，保留退出码 1。两模型 LongBench 小样本执行成功，验证真实 BF16 原始 KV 的 XOR/RS 恢复。
- 修复 loopback benchmark 的 deadline 与候选完成顺序，按实际到达时点判断并复跑。初版结果作为诊断归档。确认三节点缺失超 RS(6,4) 能力。
- Trace 只按首块划分导致两份 trace 都没有测试集。复核原字段后，用首个非公共 prefix 进行组划分，隔离只含公共前缀的记录，保留首版 audit。最终模拟补上三节点缺失，检查固定阈值代理真正进入 fallback。
- 复核上游 PR/API、下载并检查 Holemiss 归档，服务器未合入。ECPrefix 四个 ACM 入口返回 403，官方实现仍未取得。独立取得并实际运行官方 Mooncake Store 0.3.14。
- 阶段结论 PARTIAL。现有结果和原始 run 元数据可审计。阻断官方 ECPrefix/Holemiss 与多规模统一 GPU 性能的事实见 BASELINES.md。
- 本地原目录的 .git 创建受工作区保护，使用独立 Git 元数据目录和指定工作树。公开 phase2 分支；服务器同步采用 git bundle，实验数据文件另行以 SHA-256 校对。公开提交保留代码、小体量科研记录和处理后表格，原始大批次与私有日志保存在项目目录和实验服务器。

## 2026-12-09 · Phase 2.5

- 核对 0770247、本地、GitHub 与服务器历史状态；读取 20 个历史原始对象并核对文件哈希。切出独立分支，远端实验目录独立于历史工作树。
- A100 可用后启动串行的 14B/1.7B 数值与性能测量，另外在固定 CPU 核组运行持久 TCP/ISA-L 批次。曾有连续 SSH connect timeout，保留控制和数据回收记录。未修改 CUDA、依赖、模型或宿主机其他作业。
- ECPrefix 仍仅有摘要证据，Holemiss 关键 PR 未合入。新增 SAFE-KV、Vosti、LLM-42、CoRun、BlockLock 与 Vidur 的边界比较。
- 固定旧门限，采用第二条同原始 KV 的匹配 Decode 参考。以同历史检查 m > 2ε 是否出现不可能的 Top-1 反转。真实文本覆盖 Qasper、Passage Retrieval、QMSum。
- 实现 V1 私有工作区、packed reverse H2D Cake、一次验证 SHA-256 的读取封装和持久 TCP 独立 lane。此前的原始失败保留于 Phase 2。

- 主结果回收后验证 14B 固定 seed 的对齐 logits：匹配正常缓存保留首选 ID 198，SDPA 局部重算切换至 871，候选 logit 差符合 near-tie 界限。保留旧 0/8 失败。
- 完成三种布局的持久读压力测试。仿真独立测试等待与排名误差不通过。重复仿真启动因输出路径已存在返回 1，完整第一份 sim.jsonl 仍保留。保留任何超时或质量问题。
- E2E 首次运行 18 分钟超时，记录 exit 124。末两种相同测试布局的策略以 111.84 秒完成补跑，两份原始 JSONL 独立保留；合并 1,440 请求及 24 个布局记录。两个模型真实文本检查成功，QMSum 输入从已固定 LongBench archive 取得。
- 研究停在 Phase 2.5 审查门禁。固定组合实测相对最佳对照退化，现有仿真无法为系统级 Oracle 提供可靠尾部能力。独立候选的立项结论记录在 RESEARCH_DECISIONS.md。

## 2026-12-09 Phase 3A

- 以 Phase 2.5 `e32fc9a` 建立 `phase3a`，保留 `phase2`/ `0770247`。核对历史实体实验输入，首选旧收包事件的离线机会分析。
- 实现 admission 只绑定一次、校验与旧编码版本隔离、精确恢复后本次局部 replay、取消后 drain、GPU 工作区 fence。验证了迟到原片可使本次跳过重算，也验证两个迟到 Parity 可以补两个已确认的缺失原片。CPU 入口故障（系统缺 `/usr/bin/time`）留档后改用 shell builtin，完成运行。
- 增加稀疏批量、分层有序消费和 Cascade 合并正确性对照。实际运行 CPU、公开两个 Trace 和持久 TCP。从校验、批量、几何和 Trace 看，均没有直接证据能够泛化到大型在线 GPU 系统。
- 主机唯一 A100 在多次查验期间有其他 CUDA 任务。本阶段不抢占，GPU pilot 证据保持空白。CPU 测试使用两条限定核心和既有依赖，未修改全局环境。保留一次包含等长组的 CPU 批量运行的 210 s 超时；另跑缩小的 Ragged 对照。
- 重查 ECPrefix、Holemiss 及近期 AsymCache、CacheWeave、BlockLock 和 Vosti；前两者保持复现限制。本轮停止于有证据支持的 CPU 与 trace 验证，研究决策见独立报告。

## Phase 3A A100 续跑

查验最初的 CPU 与 Trace 归档后，等到 A100 空闲才执行 GPU；首个启动进程因系统没有可执行的 /usr/bin/time 返回 127，保留了退出记录。改用 Bash 内建 time 后完成首轮、保存原始数据，再以独立预热制造干净的配对场景。固定和延迟两种策略共享校准门限，时延 SLO 与输出一致性独立记录。另以匹配的同一回放代码比较 sequential、整批及宽度分桶。所有 GPU 任务在现有项目环境中串行执行。

三布局实体配对结束，两种 late 的少重算均已测量。Hybrid 仍落后纯原片 late，保留全部负结果。分层预取、批量、两种模型真实文本开发诊断及 2K 逐层精度定位已归档；正式质量非劣效、生产混跑和官方复现仍有缺口。复跑 CodedKV 现有十项控制、存储和取消单元测试全部通过。

## Phase 3B，2026-12-10

- 以 `677815a` 建立独立分支和服务器 worktree，Phase 3A 的 10 个原始 A100 文件 SHA-256 通过。服务器已有作业时先完成 CPU 和 TCP；短暂空闲窗口运行真实 Qwen3-1.7B 8K/16K 的 FA2 分页与 Ragged 筛查，取得时延与失败门禁结果。
- 建立带版本 fencing 的恢复成员、真实开放环混跑、预解码的实体 TCP 处理、以及真实 Trace 索引驱动的有限预算试验。完整校验输入/解码结果，保留吞吐与精确完成的实际取舍。
- 作者 MultiNews 独立分组已在两地核验并封存。记录上游无源文本的单行，源/目标对齐不变。两个公开实现基线的精确版本与部署边界进入文献记录。

- 空闲 A100 窗口中追加实际混跑、算子级替换、无 Oracle 的前层几何干预、封存 Qasper 的两个模型，以及真实 GPU admission 的 BF16 Parity 对照。用少量有物理证据的试验判断机制；原 Phase 3A 负面结论与新的失败格均保留。

- 新增缺页 NaN 负对照，证明每层回放先写当前缺失槽位，再读取合法历史。独立源页不变。环境端现有与新增回归总计 13/13 通过。所有 Phase 3A 结果文件相对基线无差异。

- 14B MultiNews 首轮以 1,500 秒上限运行，退出 124。保留 30 个完成的四臂组及另一个文档的部分输出。仅在同内容模型与同评估后端、封存选择再次核验后继续剩余组。

- 完成高 offered rate 的零恢复配对。低 offered rate 对照仅完成一个 seed 后超时，并出现异常启动与服务时间。作为失败运行原样保留，未用于支持正常解码改善。

- Nsight Compute 的 Paged 采集尝试触发 160 秒上限，产生零内核记录。随后空闲设备窗口结束，跳过 Gather 采集，未改动或终止其他 GPU 作业。

- 两个启动器在设备空闲窗口边缘同时启动，短 Attention 数值诊断与摘要续跑的进程墙钟重叠约 18 秒。没有把它们的时长作为性能对照。启动器已改用跨进程互斥锁，保留日志以便审计。

## Phase 3C

从 d386c01 建立独立 phase3c。保留历史失败和封存组。GPU 普通正确性实验改为实测空闲显存减峰值预算与余量，正式成本实验单独请求隔离。设备内外进程与利用率按秒记录。1.7B、14B 四样本同成本层选择、二请求真正 Paged 投影分组、固定页池成本扫描及六档容量扫描完成。原型参考捕获返回 None 导致一次退出，修复后定向复跑，原失败保留。AsymCache 在项目独立虚拟环境中实际尝试构建，处理缺少 setuptools_scm 和源码归档版本信息。


### Phase 3C 实测与阶段归档

完成两模型4seed等层数几何对照、真正二请求Paged Ragged、新Qasper文档单/双洞开发诊断、固定页池0/1/4/16/64/128Query与容量扫描。新文本不复用封存质量结果调参。13项继承的EC/传输/ownership回归通过。原型回调返回None失败保留，修复后定向通过。Profiler首次聚合误含注释范围，保留原始并在派生数据排除，不能使用旧求和值。

本轮默认显存预算准入，允许单卡多进程；严格成本窗口单独准入。一次失败分页任务与14B重叠，峰值35254MiB，无OOM。并发Launcher时间不当GPU活跃时间。

独立研究记录、三篇计划与ReplayStability初稿建立。整体PARTIAL，ReplayStability EXPLORE、SparseReplay与限定原题CONDITIONAL GO。AsymCache实际构建和离线依赖失败/修复保留完整日志；生产收益未放行。同步状态与准确归档HEAD见交付SYNC_STATUS。停止后等待审核。


复用已缓存完整Mistral-7B，新增full-attention参考架构门禁与小模型正常/负对照，最终15项回归通过。Mistral几何未重现大异常；新真实文档单/双洞均短输出一致。AutoTokenizer缺少慢版材料失败，未改共享模型；显式原生JSON适配重跑成功，保留失败与新身份。新增结果不能升级为跨家族分页或任务质量结论。


最终追加固定16K跨页256/512/1024Query筛查，原常数模型外推误差15.11%，没有删去大Query或更改模型。两个限定CPU编译窗口超时124，记录所有依赖中转与编译缓存，未运行出官方AsymCache。GPU和编译任务均已退出。研究worktree建立；三处SHA及必要原始结果哈希最终核对后同步。


## Phase 3D，2026-12-11

完整交接包含本机私有RESEARCH_HANDOVER，未将其私有连接信息纳入Git。核验当前工作树无未提交改动后从4c0d33a建立phase3d。追加六档容量增量更正，不修改历史原始数据。

优先级：S恢复已有Ninja增量缓存并给出资源感知的完整编译预算；同步做静态分页/CUDA Graph排除原型开销。E先测真实最后缺片与完整prefix-block容量；N按同选中Token分母、双参考和合法AA/BB/AB/BA轨迹作机制证伪。新方法不使用3B封存组调参。正式性能隔离，数值任务允许显存预算内并发，全部失败单独留档。首轮100连接超时、233可达但到100超时；用户恢复100后重新连通，未用233运行GPU。
