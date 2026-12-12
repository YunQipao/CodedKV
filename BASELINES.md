# CodedKV-Read 基线与实测
## Baseline list

2026-12-09 锁定五项核心基线，按下表记录论文复现状态。代理仅能验证共有机制。结果、代码版本和状态按实际测试追加。

| 核心基线 | 状态 | 来源、选择依据与适配 |
|---|---|---|
| ECPrefix | Blocked | [DAC 2026](https://doi.org/10.1145/3770743.3804204)；[会议摘要](https://63dac.conference-program.com/presentation/?id=RESEARCH1632&sess=sess140)与[作者实验室](https://storage.hust.edu.cn/info/1014/2001.htm)公开了热点对象、Adaptive Striping 和 Pipelined Reading 的存在。正式实验模型、布局、选择条件及实现 Commit 均待核实。它最接近本文的正常编码读取，也是结论的主要外部有效性门禁。 |
| EC-Cache | Inspired | [OSDI 2016 正文](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/rashmi)；保留 Any-k、late binding 的方法学对照价值。首轮仅用单机对象读取代理验证超额读取及规避慢节点，未取得正式原型 Commit。对照近期 ECPrefix。 |
| Cake | Inspired | [ICML 2025 正文和附录 B](https://proceedings.mlr.press/v267/jin25d.html)；原文基于 vLLM 0.6.2、LMCache 0.1.4，在 A100 80GB/H100 上运行长上下文，前向计算从前到后，加载从后到前并会合。独立作者代码版本未找到。若仅实现双向并行机制而未适配原引擎调度，保留 Inspired。近期对照 CacheSched。 |
| Holemiss | Blocked | [核心 RFC](https://github.com/vllm-project/vllm/issues/65172)；[#68377](https://github.com/vllm-project/vllm/pull/68377) Open、[#70627](https://github.com/vllm-project/vllm/pull/70627) Draft、[#71827](https://github.com/vllm-project/vllm/pull/71827) Open。研究提交候选 `20d65ec712faee98f6755bc840605ad285c73085`；运行前须核定连接器、worker 及版本范围。 |
| Mooncake Store | Official | [FAST 2025](https://www.usenix.org/conference/fast25/presentation/qin) / [官方仓库](https://github.com/kvcache-ai/Mooncake)；实际缓存路径与生产 trace 来源，正式 P/D 平台、Store 吞吐与本文单机模型计时分开。已运行官方 0.3.14 同机 TCP data path，commit e1ea5d31bb5e46ff2df9f90e7c2fbaf52fcdee8c。生产调度及 vLLM connector 集成继续待核验。LMCache 为连接器候选。 |

| 强制对照 / 参考 | 复现状态 | 正常入口与边界 |
|---|---|---|
| No Cache、Full Cache Hit、Prefix-Only Reuse、Ideal Read | Reimplemented | 同一 Transformers 模型和输入；Full hit 使用驻留 KV，Ideal Read 为零传输时间参考。 |
| Direct Read、Selective Replication | Reimplemented | 从同一存储接口读原始对象；同预算执行热点复制后比较。 |
| Uniform EC (XOR/RS) | Adapted | 使用 Intel ISA-L C 内核，等大条带、系统码、原始字节和版本校验。 |
| Query-Hole Only | Inspired | 基于 [#25950](https://github.com/vllm-project/vllm/issues/25950) 在 HF 中实现原位置、全层、同上下文选择性重算。与 vLLM Holemiss 分开。 |
| ECPrefix + Holemiss | Blocked | ECPrefix 全文及 Holemiss CUDA 复现门禁尚未通过。 |
| 固定阈值 Any-k + Query-Hole | Inspired | 仅仿真。校准集在 4/8/16/24/45 ms 选择固定阈值。截止前以 k 个有效片做精确恢复。截止后对一/二个缺失的系统分片执行局部 replay，其余回退 prefill。所有迟到读在模型中继续计费。 |
| GhostServe | Blocked | [MLSys 2026](https://proceedings.mlsys.org/paper_files/paper/2026/hash/d99e8e80a6c41e148db686918dd7eab3-Abstract-Conference.html) / [artifact](https://github.com/project-ghostserve/26mlsys-AE-GhostServe)，主要口径为 TP GPU 故障恢复，论文 8×H200，单卡正常缓存读取场景无法公平直接比较。 |

复现状态描述实现来源。是否实际运行、是否通过、配置和样本见后续结果，无记录的条目均未验证。

## 阶段门禁

| 阶段 | 状态 | 证据与未完成项 |
|---|---|---|
| P2.0 | PARTIAL | 本地、GitHub 与服务器核验完成。基线清单已冻结。ECPrefix DOI/摘要已核验，全文和官方实现为 BLOCKED。 |
| P2.1 | PARTIAL | Qwen3-1.7B 单卡 1K/4K 与故障负对照通过。Qwen3-14B 的 1K 随机 probe 因自由 greedy 门禁中止；真实文本小样本另行完成。 |
| P2.2 | PARTIAL | ISA-L XOR/RS、单机 Any-k 及同预算复制实测完成。ECPrefix 完整复现 BLOCKED。 |
| P2.3 | PARTIAL | HF Query-Hole 通过 1.7B 单洞和非连续洞；Cake 代理完成，Holemiss 归档补丁已静态应用，CUDA 官方路径 BLOCKED。 |
| P2.4 | PARTIAL | 真实 KV 编码、DRAM/H2D、warm filesystem、TCP loopback 和 GPU 争用诊断已测。SSD 介质验真、GPU 间/多机、逐层恢复深度等未覆盖。 |
| P2.5 | PARTIAL | 有独立校验和测试、真实 trace 的仿真、同冗余预算单机实验和固定阈值组合。尾部仿真误差较大；组合未建立可信实体端到端性能。 |
| P2.6 | PARTIAL | 五次重复与机械生成的图表、原始审计记录已归档。正式端到端基线矩阵、在线并发 SLO 和外部引擎对照未验收。 |

## 实现、正确性和模型质量

- HF Query-Hole 重嵌入被移除的原始 token，保留绝对 Position/RoPE，显式因果 mask，逐层写入请求私有缓存，再由该层注意力访问有效前文。它会拷贝原 KV 并清理被移除位置，无 paged/asynchronous vLLM 调度。缓存身份包含权重和 tokenizer 内容清单、token 摘要及 dtype。回放参考仅 TP1、BS1、标准 Qwen 全注意力、全层 token 恢复。对于在线系统，无法确认可用的缓存应回退到已验证连续前缀或全 prefill。
- 1.7B 在 1K/4K 中间单洞及两个不连续洞的修复 KV relative L2 为 0.00990–0.01161，pooled cosine ≥0.99993、logits KL ≤0.00159、|ΔNLL| ≤0.02354，四组各 8/8 自由 greedy token 相同。保留 KV 逐值不变。错误 Position/Mask 均被门禁识别，错误上下文/权重标识以及 token 内容与原身份不匹配均被拒绝。
- 14B 的 1K 单洞 relative L2 0.00919、cosine 0.999958、KL 0.000802、ΔNLL −0.00129，但自由 greedy 0/8，teacher forcing 7/8。首 token 不同，其余因自回归路径分叉。按原阈值退出，保留失败输出。LongBench 的同模型内容配对试验中，Qasper 修复生成完全一致 5/6、F1 0.464 对 No Cache 0.463，Passage Retrieval 一致 6/6、分数 0.500。1.7B 分别为 6/6、F1 0.236，以及 5/6、分数 0.500，均和 No Cache 同分。样本只支持质量诊断。 [完整分数](results/processed/longbench.csv)
- XOR(4,3) 与 RS(4,3)/(6,4)/(10,8) 在 1、31、64、4,097 与 131,072 字节上覆盖可恢复的全部 k-shard 组合，另做随机采样、容量校验。对两个真实模型长文 Prefill 的 16-token BF16 block，XOR(4,3) 和 RS(6,4) 恢复的原始数据逐字节一致。单元测试覆盖分片损坏、旧版本/近似侧信息拒绝、重复分片、不足 k 片、错误 manifest 及解码校验失败。身份或完整性失败时拒绝该分片。
- Slot 测试确认取消后等待 transport drain，旧 generation/重复回执无法释放新的 owner。物理 loopback 读在发出响应后继续 drain 已发请求，记录 drain wall 和已接收字节，收包在各请求独立缓冲区。官方 connector 的 DMA、page reuse 和多 rank 事务属于后续限定验证。
- Cake 代理每 256 token 做前向 chunk，并从尾部在 CUDA copy stream 加载 H2D，两个方向相遇后组装 KV；先经过同一质量门禁。HF DynamicCache 追加、逐层 copy、每量子同步与合并增加开销。官方 Cake 使用 vLLM/LMCache 调度及长上下文，当前代理结果不能外推至官方绝对性能。

## 实际测量

Qwen3-1.7B、A100、BS1、BF16、16-token 中间洞，五次稳态重复。下表为 TTFT P50 ms。完整输入、多个洞、warm-up、TPOT/E2E 及按次资源见导出 CSV。

| 基线 | 1K | 4K |
|---|---:|---:|
| No Cache | 29.58 | 111.67 |
| Full Cache Hit / Ideal Read | 21.43 | 26.80 |
| Direct Read（pinned DRAM→GPU） | 25.94 | 45.46 |
| Prefix-Only Reuse | 24.59 | 82.79 |
| Query-Hole Only | 45.59 | 56.45 |
| Cake Inspired | 76.92 | 289.81 |

Query-Hole 的恢复 P50 为 24.09/29.77 ms，所测单次 1K profiler CUDA activity 合计 11.90 ms。4K 的中间洞相对连续前缀回退少 26.34 ms TTFT；1K 在该配置下没有节省。Direct H2D 传 117,325,824/469,647,360 字节分别为 4.88/18.76 ms（含同步）。受控 BF16 GEMM 背景进程下 1K/4K Query-Hole TTFT 为 46.80/50.40 ms，No Cache 为 37.12/161.89 ms。空闲 4K batch 与争用 batch 的 Full Cache Hit 时延也不同，单一配对运行不足以判断负载对收益的方向。 [GPU 延迟](results/processed/gpu-requests.csv) · [正确性](results/processed/gpu-gates.csv)

6 个同机存储进程，RS(6,4) 和热点复制使用 50% 冗余。每单元为成功数 / 400 及成功请求读 P95（ms），包含 event loop 排队与数据完整性处理。

| 场景 | Direct | Selective Replication | Uniform EC | EC-Cache Any-k Inspired |
|---|---:|---:|---:|---:|
| 正常 | 400 / 2.50 | 400 / 2.52 | 400 / 2.36 | 400 / 2.65 |
| 单独慢节点 | 252 / 27.25 | 391 / 13.23 | 400 / 33.48 | 400 / 31.84 |
| 两个相关慢节点 | 234 / 42.29 | 387 / 13.54 | 400 / 32.60 | 400 / 35.24 |
| 单节点对象缺失 | 234 / 11.97 | 390 / 12.42 | 400 / 29.41 | 400 / 23.29 |
| 三节点对象缺失 | 109 / 10.74 | 375 / 12.64 | 0 / — | 0 / — |

同预算下，Any-k 在单慢/单缺场景相较 Uniform EC 降低成功请求 P95，在相关慢节点场景顺序反转。正常模式 Any-k 对每个对象收到约 384 KiB payload，Direct 256 KiB；正常读的超发增加 50%。三缺失副本位置恰好跨过故障集合，复制成功率对该布局和热点高度敏感；此场景 RS 仅剩 3 片，应全部拒绝。首次读 harness 让事件循环中晚于 deadline 完成的任务进入候选集合，复核后按完成时间严格处理并重跑。首次数据作为诊断保留。 [读延迟与失败](results/processed/storage-requests.csv) · [容量与维护成本](results/processed/storage-layout.csv)

| 基础路径 | 配置 | 实际 P50 |
|---|---|---:|
| ISA-L XOR encode / recover | XOR(4,3)，256 KiB/shard，内核 | 38.76 / 37.92 µs |
| ISA-L RS encode / recover | RS(6,4)，256 KiB/shard，内核 | 66.71 / 51.55 µs |
| ISA-L RS encode / recover | 同大小，含 SHA-256 与缓冲区 | 1.66 / 1.18 ms |
| DRAM copy / warm DPC read | 256 KiB，随机访问 | 10.99 / 31.05 µs |
| Mooncake Store get | 64 KiB / 256 KiB / 1 MiB，50 次每配置 | 0.280 / 0.416 / 0.997 ms |

Mooncake 官方 Store 的三个尺寸均逐字节一致，软件自动启用了同机 memcpy 快路径。官方数据栈、进程间 TCP 代理和真实跨机带宽各自有独立口径。 [完整编解码](results/processed/coding.csv) · [本地 I/O](results/processed/local-io.csv) · [Mooncake](results/processed/mooncake.csv)

## 仿真、硬件资源和外部有效性

- 单机校准使用同步 TCP 读与实测 ISA-L cost，验证/独立测试使用后续重复。测试集中，正常 Any-k 的真实/模拟 P95 为 2.64/0.83 ms，单独慢节点为 31.46/5.23 ms，误差对客户端队列、并发 socket 处理和实际服务分布敏感。模拟结果支持机制检查，尾延时与策略排序缺少硬件校准。 [配对校验](results/processed/sim-calibration.csv)
- Trace 有 584 条独立对话和 1000 条独立 tool/agent 适用请求进入回放，保留数据来源和筛选流水。在三节点缺失的 tool/agent trace 仿真中，固定阈值组合完成 653 次局部恢复与 344 次完整 fallback，仍考虑未命中请求；P95 441.22 ms，纯 Query-Hole 的 P95 371.15 ms。校准所选 45 ms 阈值在该 held-out 场景偏慢，保留负结果。ECPrefix 全系统基准和端到端组合性能依旧缺失。 [阈值校准](results/processed/sim-thresholds.csv) · [真实 Trace 仿真](results/processed/sim-traces.csv)
- 最终无背景 1.7B GPU 程序内 wall 55.48 s、峰值 GPU allocated 4.56 GiB / reserved 10.59 GiB、CPU 峰值 RSS 约 4.16 GiB。争用测量程序 56.35 s，竞争进程持续 65.54 s、峰值 104 MiB，和测量重叠。14B 合成 probe 从 Shell 启动至失败 89.57 s。两个 LongBench 校验程序内 wall 14.96/38.23 s，分别峰值 GPU allocated 5.84/31.27 GiB。所有 GPU launcher（含失败和重复、剔除未能启动的命令）累计进程 wall 约 418 s；该口径不是 GPU 活跃时长。 [GPU 资源](results/processed/gpu-resources.csv)
- 适用边界为单卡短上下文、合成注入、同一引擎和本地缓存。正式阶段还缺用于上线的异步传输/ownership 端到端验证、重复 GPU 并发、跨机实测与校准、完整模型质量样本和 ECPrefix 对齐。代码和结果可复查，阶段整体 **PARTIAL**。

## Phase 2.5 扩展

Phase 2 第一次循环的失败/成功及原始数字均继续保留。新增 V1 HF Query-Hole 工作区、packed Cake Inspired，先按匹配 Decode 验证再计时。增加一致完整性检查下的 k-first、k+1、Delayed Hedge、负载感知、Any-k、同预算热复制与三复制，并连接 BF16 真实 stripe 和模型解码。新增数据与判定见 [PHASE2_5_REPORT.md](PHASE2_5_REPORT.md)。ECPrefix、Holemiss 官方端到端状态仍为 BLOCKED，实体组合标为代理。

## Phase 3A 追加对照

原始 Phase 2 / 2.5 的结果与失败门禁均保留。新增可运行的回放基准比较同一发送计划下的固定与 admission 封闭，也保留无 EC 两个版本；详见 [恢复路径](LATE_BINDING.md)。B/C 数值对照以同样 BF16 输入、相同因果上下文和原串行 replay 为准。公开实验表由 raw 自动生成至 `results/phase3a/processed/`。Cake 仍为 Adapted/Inspired 代理路径，实际官方 Holemiss CUDA 和 ECPrefix 的 BLOCKED 状态持续有效。

## Phase 3A 匹配增强基线

用同一个真实 A100 Qwen3 BF16 执行器和持久 TCP 比较 Direct、同空间热点复制、Any-k、Delayed Hedge、固定及延迟 Query-Hole、固定及延迟 Hybrid。储存主对比中 RS 与热点复制均采用 50% 冗余；同故障保证的三复制只保留既有基线，Phase 3A 在线 pilot 未执行它。冷启动、初始化、独立校准、验证、正式 offered 请求及传输 drain 均分开记账。共享权重的密集匹配批处理另外作为重算基线；其结果不能与 Holemiss B300 生产路径速度直接比较。 [在线方法](LATE_BINDING.md) · [批量重算](REPLAY_OPTIMIZATION.md)

## Phase 3C 对照与限制

本轮固定前层、后层和随机同层数几何，普通 256-token chunk，匹配 singleton Paged，固定页池 Query 扫描和直接跳过 Forward。默认保留相同模型、位置、历史、精度。全部样本和失败入档。AsymCache 官方 commit 在独立环境中尝试 metadata/扩展构建，尚不计 Official 完整复现。成本平台只用于受限区间查表，不视为生产系统收益。详见 PRODUCTION_BASELINES.md。


Phase3C补充：几何控制新增同层数前/后/随机对照、两个新真实文档单/双洞；固定页池低Query扫描、显式零Forward、单次CUPTI采集。它们是Reimplemented/Adapted机制先导，不是官方Holemiss。AsymCache固定源构建未等于完整官方运行，不能据此比较吞吐。所有细表和新资源记录见PHASE3C_REPORT、GEOMETRY_CONTROL、EXECUTION_COST和CAPACITY_ANALYSIS。严格Greedy反例与3B封存质量结果保持原判定。


## 独立候选项目：SparseReplay

2026-12-10建立独立worktree，继承Phase3C归档9fa0a58。保留既有历史，不复用封存组调参，不创建新公开仓库。研究范围与决定性缺口见本目录PAPER_PLAN.md，当前并未放行正式投稿。共享模型通过运行参数引用，不复制权重。

## Phase 3D 基线升级

StaticReplay Graph为固定身份、固定地址、COW私有页的匹配执行器，成熟Graph技术用于排除旧原型因素，36计划KV逐字节匹配。AsymCache官方FA2/MSA组件已在A100构建并通过24格数学参考，普通v0 Paged Decode/Chunked Prefill/Decode Graph已运行；完整官方缓存策略与非连续恢复系统仍PARTIAL。Holemiss及ECPrefix的复现边界见PRODUCTION_BASELINES.md。真实两Stripe EC、复制与原片回放的全部测量见physical.csv；失败、错误Any-k先导标签和资源限制不删除，不声称已超过未部署系统。


## Phase 3D 独立研究记录

继承主线bf88255的真实实验、代码与失败记录，不复制模型、不新建公开仓库。本分支聚焦排除Host原型因素后的执行成本、原生MSA资格与真实混跑。当前CONDITIONAL GO于收窄问题；成熟基线已升级，但没有新的动态策略或恢复Goodput贡献成立。数据来源及未完成门禁见PHASE3D_REPORT.md与本分支更新后的PAPER_PLAN.md。


## Phase 3E 新增对照与限制

原生异步加载基线为Adapted fixture：固定恢复、简单 admission Late Binding、等待所有验证完成、以及只用于资格的首Tile完成控制，共用native页和真实TCP字节。forced-no-cache hook只分配私有缺页，不作为“数据到达”证据。64/128原始对齐继承3D，小洞是扩大窗口的Adapted路径。完整Holemiss/ECPrefix未复现，不能宣称超过。

CPU保护筛查分开评估direct、RS(6,4)、三复制、热对象整对象双复制，配LRU/LFU/GDS/heat×解析cost。早期hot仅复制四片中两片，单独保留为legacy半对象代理；新增hot_full强对照，不以弱半复制代表成熟热点复制。GDS工作量代理不是实测GPU延迟，所有冗余都扣实际空间。生命周期基线因真实session/end字段缺失未运行，不伪造字段。


## Phase 3E 续审说明

CPU主对照为direct、整热点两复制、三复制、RS(6,4)，共同使用417/613/829三个布局和LRU/LFU/GDS/热度×解析工作量；原半对象热点复制48格只作历史代理。byte accounting、真实loopback功能与正式native服务严格分开。phase3e_evidence.py拒绝重复完整单元，剔除未end运行并报告每格匹配布局数。新增容量门禁验证同请求不能利用自己的即时填充、冗余空间影响准入以及两节点容错。官方资格仍按PRODUCTION_BASELINES，不提升为完整论文复现。


### Phase 3E主机恢复后的资格补齐

已取回native17-mixed：5例既有Decode与恢复Prefill真实同Forward，目标32Token及附带普通128Token分别匹配Full Hit，私有页毒化/有限值通过。它们仍属原GPU共享功能窗口，不能当隔离性能或独立质量NI。总计22个目标功能请求，14个严格毒化检查。正常服务日志配对为独立无恢复校准，不代表官方完整AsymCache策略或新恢复调度收益。原生路径为Adapted，Holemiss完整作者路径及ECPrefix仍未完成。
