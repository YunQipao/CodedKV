# CodedKV-Read：基于 EC-Cache/ECPrefix 与 Query-Hole 的计算感知编码读取

- 英文题目：**Recomputation-Aware Coded Reads for Distributed LLM Prefix Caching**（暂定）。
- 课题一，独立项目；目标会议 INFOCOM、HPDC、FAST、NSDI。
- 阶段：Research Investigation and Preparation，2026-12-09。**不编写实验代码、不执行实验；所有目标、推导和时间/资源数字均为计划。** 课题保留，待用户审核后进入 Phase 2。

## 1. 原始问题与贡献

**通俗解释。** 多个缓存节点保存一个已经计算过的长 Prefix；GPU 为了获得全部历史 KV 可能被最慢的节点阻塞。EC-Cache 和 ECPrefix 允许读取任意足够多的分片，绕开慢节点，但如果连足够的分片也无法按时获得，仍要等待或放弃。Query-Hole 表明只要已经取得的 KV 是同一模型、同一位置、同一原始正确计算的结果，即使中间缺一块，也可能只重算缺失位置而保留后部状态。这里的真实问题不仅是故障，而是正常读取中的尾延迟和负载倾斜。目标是允许主动不等一些慢数据，同时利用 EC 提供的精确恢复路径和可控 GPU replay 填补缺口。

**具体例子（假设，不是实验）**：一个 prefix 的 6 个逻辑块分为两个 independent systematic (4,3) XOR 条带：P1=D1⊕D2⊕D3、P2=D4⊕D5⊕D6。D1,D3,P1 可在 10 ms 到达，D2 预计 70 ms；D4,D6 在 12 ms 到达，D5 与 P2 预计 80 ms。系统可在第一个组用真实原始 D1,D3,P1 精确恢复 D2；第二组保留 D4,D6 并 replay D5（仅在其必要前序 KV 全部可用后开始）。若第二组 GPU replay 包括等待、写入和验证的关键路径是 15 ms，且解码等额外成本可忽略，则不必等到 80 ms；实际需实测。**不要**把重算后的 D5 送回旧 P2 作已知符号；重算后的 D5 也不一定能与源 D5 逐位一致。例子只显示多条带的可行选择，不证明优于动态 Cake 或 ECPrefix。

**专业解释。** 不把“完整编码对象可解码”作为启动推理的唯一必要条件；将精确可识别的物理子集与模型 replay 计划联动。以同一输入、原始因果依赖和版本正确的 KV 为目标，所有需要的 KV 最终必须有效；不做 attention pruning、不丢弃语义信息、不用普通 parity 直接参与浮点 Attention、不假设所有 KV 可精确重算。场景主要是远端 cache load 阶段，GPU/模型和原始 token 尚可用。故障与正常慢节点分开评估；不要求 P/D 分离，更不等于 GPU rank 故障恢复。

**拟贡献类型：** 新系统方法 + 实证/机制发现；若核心假设失败，也可形成边界与负面结果，而非强行开发。

**一句话贡献（待证）：** 将编码的部分精确可恢复集合与同上下文的非连续选择性重算联合建模，在不提高持久冗余和不牺牲推理质量的条件下，减少正常远端 Prefix 读取中的关键路径等待，超越单独 EC 读取、加载/计算并行及其直接拼接。

## 2. 文献约束及研究边界

- [ECPrefix DAC 2026](https://63dac.conference-program.com/presentation/?id=RESEARCH1632&sess=sess140)：已覆盖热点编码、自适应条带、流水读取；全文缺失是本研究最重要的查重 blocker。[EC-Cache OSDI 2016](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/rashmi)：any-k late binding 非新。
- [Cake ICML 2025](https://arxiv.org/html/2410.03065) §4/5.1：前部重算、后部加载相遇，动态分配 compute；已观察位置成本非均匀、I/O 与计算并行，须使用强对照，不能将普通三选一作为贡献。
- [Holemiss 2026 RFC](https://github.com/vllm-project/vllm/issues/65172) 和 [Query-Hole RFC](https://github.com/vllm-project/vllm/issues/25950)：选择性 replay 及 validity/ownership 已存在，不能称首个非连续复用；针对局部 cache load 失败，生产级支持仍不完整。
- [GhostServe MLSys 2026](https://arxiv.org/html/2605.00831v1) §4.2：EC 和前部重算混合已有；场景为机内 TP cache checkpoint。 [CacheGen](https://doi.org/10.1145/3651890.3672274)、[Bidaw](https://www.usenix.org/conference/fast26/presentation/hu-shipeng)、[COAR](https://stlab.wnlo.hust.edu.cn/nr.jsp?urltype=news.NewsContentUrl&wbnewsid=2040&wbtreeid=1046) 约束网络/计算协同创新。
- 课题一只做运行时读取与恢复决策，第一版固定等保护 RS/XOR 布局；不以非均等持久编码布局为贡献（该问题属于课题二）。不借故新增跨模型/Parity Attention/训练课题。

## 3. 核心假设（4 条，所有阈值均为预设建议，尚未测量）

| ID | 理论依据与成立条件 | 支持证据/预期现象 | 证伪与处理 |
|---|---|---|---|
| H1：现实读取存在有价值的可绕过局部慢块 | 外部 cache pool 共享/负载倾斜；请求有一定长 prefix、块级有效性；慢块不全是共同瓶颈 | 在至少两类真实 trace 到达/热度下的校准网络场景，存在稳定的原始子集可提前获取，且读取 P95 尾部存在局部差异；正常请求中有可行动决策机会 | 若只有人为极端故障、共同 NIC 饱和、普通 coalescing/复制消除尾部，则正常收益假设失败；记录适用区间，仍保留故障路径分析 |
| H2：选择性 replay 的 GPU 成本足够低且可安全执行 | Holemiss 的单洞；保留可信后缀；完整因果依赖、本地 token、GPU budget | 小模型真实 profile 在合理的到达时差内出现 replay 胜过等待/EC 的区域，质量门禁过关 | 任意优化下 replay 总比读取/EC 贵，或数值/ownership/因果不可靠，停止主动 replay 实现；保持负结果 |
| H3：编码可识别集合与 replay 组合有额外价值 | 多个条带/局部恢复、非连续读取、不同完成时间；EC 必须使用原始字节 | 用真实 profile 的离线 oracle 相比最优可调参 ECPrefix-like、Cake-like、无 EC replay 及直接拼接，至少两个非极端 test regime 受影响 P95 TTFT 改善 ≥10%，同时没有健康 P95 >5% 退化、goodput 不下降 >3%（配对 CI） | 若即使离线 oracle 在合理预算下也接近强基线（例如 <5% 改善或 CI 跨零），不开发复杂调度；记录为什么编码是冗余选项 |
| H4：因果依赖与精确可恢复集合联合规划能胜过独立阈值 | 多条带约束、GPU/网络共享、有效 prefix dependency；行动改变队列 | 在线 planner 在 holdout workload 比简单调度达到 ≥10% P95 改善或同 SLO goodput ≥10%（至少两种负载），存储预算相同，计入取消字节、解码和 scheduler 开销 | 若固定贪心/两路并行已达到 oracle，或受影响请求改善但健康 SLO 变差，删减复杂度、报告收益边界；不是更换课题 |

质量/正确性失败具有否决权。H1/H2 失败不妨碍形成研究边界报告，但不应以合成极端参数伪造普适收益；H3 未过不得开发完整系统；H4 未过保留简单实现，不夸大论文贡献。

## 4. 初步技术方案

### 4.1 对象和失效模型

定义逻辑对象 i=(tenant, model revision, adapter revision, token-prefix hash, token interval, layer group, TP rank, format/layout, epoch)。每个物理 chunk 记录校验和、size、stripe ID、generator row、存储位置和故障域。Prefix 共享由引用计数管理，同内容只计一次。使用已提交、不可变的 cache generation；active Decode KV、上下文拼接近似值、被污染后续状态暂不纳入。正常慢 GET 只视为暂时 unavailable；永久擦除/坏 checksum 单独场景。模型权重或执行 rank 故障超出本项目。只用实际存在的原始字节；replay 作为 request-private 新状态，不借旧内容 hash 假装相同 bytes。

### 4.2 编码可识别性：必须严格遵守线性代数

在 GF(2^8) 中，每个 stripe 的同长度原始数据向量 `x=(x1,...,xk)`，systematic generator `G=[I;P]`，收到并验证的分片集合 R 形成 `y_R=G_R x`。对于未直接收到的原始 symbol i，能唯一恢复当且仅当单位行向量 `e_i` 属于 `rowspan(G_R)`（等价 `rank([G_R;e_i])=rank(G_R)`）。解码系数由求解 `a_i^T G_R=e_i^T` 获得，恢复 `x_i=a_i^T y_R`。逐 stripe 判定；不允许使用近似 replay 值增加 rank。

**关键否决事实：** 对普通 systematic MDS，若 R 中独立行数小于 k，一个未直接收到的系统符号不能被唯一推出（否则 R 加上该系统行不再独立，违背 MDS）。因此普通 RS 下 partial exact recovery 只是已到达的系统分片；只有 ≥k 的某个 stripe 才能精确恢复其全部/所需部分，或在有独立局部 parity 的非 MDS 布局中得到部分符号。不能声称“不到 k 个 RS 分片也能解码”，更不能把纯 replay 当成纠删码增益。第一版固定 systematic RS，利用不同 stripe 进展；LRC 局部路径作为固定布局敏感性/基线，不把课题二的新布局偷换为 A 的唯一创新。

### 4.3 Query-Hole 的合法 replay

对标准 causal full-attention，layer l 的 KV 为该层输入 hidden state 经过 K/V 投影（K 还需原 position/RoPE）。恢复 token i 在 layer l 的 KV 若无 hidden state，需要执行到 l 的投影；前面各层的 query 必须读取所有合法 causal keys（<=i，包含同一 repair span 的前部 token）。已有低层 KV 不等于已有 hidden state；不能凭低层 KV 反推出第 l 层隐状态。已正确生成、随后物理丢失的其他 token/layer 状态可保留；若原始计算曾消费错误状态则必须排除依赖闭包。

单连续区间先采用独立 repair forward；多区间按原序恢复，下一 hole 必须看到前面修复并经确认的状态。高级 per-layer 并行仅在准确证明可执行时启用。读入/修复写入放在私有缓冲区，核验 slot ownership、generation、完成事件；超时 GET 仍可能 late write，要隔离缓冲与等待 terminal state；取消并不等于释放 DMA 占用，不能提前回收 slot。保留一条完整后缀/全量 replay 的 conservative fallback。实现首版不启用异步混合 speculative/TP2。

### 4.4 联合调度形式化（研究推导，非已验证结论）

状态 `s_t` 包含每个 stripe 已验证分片/在途传输、候选精确 KV 集合 `E(s)`，可用 GPU compute budget、网络和节点队列、缓存/版本/依赖、deadline。选择 `read(j)`、`decode(i)`、`replay(region, depth)`、`wait/cancel(j)`。read 获得行；decode 只能选择满足 row-span 条件的对象；replay 获得仅可用于模型消费的状态，不增加旧 G 的秩。最终满足目标 KV 以及合法依赖闭包全可用。

令 `C_i` 是状态准备时间、`T_new` 是后续普通 prefill/first decode 时间，`T_ready` 是所有必要操作 DAG 的 critical-path makespan（包括 resource contention，不是简单三项最小/求和）。目标可用 `min E[T_TTFT]+λ·CVaR_0.95(T_TTFT)+μ·wasted_bytes+ν·GPU_queue_cost`；全局约束同存储预算、每节点服务速率、NIC/PCIe 共享容量、GPU 调度预算与恢复正确性；优先使用硬 SLO 或 Pareto 曲线，权重经校准固定。TTFT 包含排队与下游计算，不能用 read latency 替代。在线无未来真实到达时间，Oracle 可见未来仅作为乐观上界。

### 4.5 算法流程和实现候选

1. 元数据索引识别有效 prefix、逻辑对象及 stripe；读取常用系统分片，记录请求级目标与可用 GPU budget。
2. 查询实际 in-flight 分片、排队带宽和完成分布；生成可识别原始对象/可执行 replay closure 候选；定期更新而非等待 read timeout 才规划。
3. **基础版本**：按 stripe late binding + 每个 hole 与读取/重算时间阈值，优先健康 decode，作为直接拼接强基线。**拟新版本**：在小 horizon 内枚举 stripe 子集与 replay closure 的资源调度，估计全局 TTFT、浪费流量和 GPU interference；先对小组精确枚举，后用 beam search/动态规划/滚动优化，时间预算内回退贪心。禁止用未来信息在线决策。
4. 执行读/解码/replay；有可用编码路径则优先精确恢复依赖；对计划取消的慢读保留 tombstone，计已发流量与 terminal 等待；按合法因果顺序 commit，后续继续推理。
5. 记录决策与每个 stage timeline，超出预算/不确定有效性立即回退；不将重算状态放回旧条带。若持久化，重新编码新的物理 generation，并计编码开销（首版默认不写回）。

可选部署：用户态 connector（最易测试，接口可能不支持 disjoint）、pinned Holemiss 修改（更真实，工程风险高）、独立 HF 原型 + CPU store（正确性容易但不能宣称 vLLM 生产性能）。选择顺序：HF→固定研究分支→真实 connector，所有策略使用同一 replay 原语，不为我方独享优化。A 的编码格式固定，条带对象粒度实验仅为公平 sensitivity，不引入新的持久 UEP 设计。

## 5. 基线、Benchmark 与公平性

| 核心 baseline | 复现计划/难度 | 必要公平条件 |
|---|---|---|
| ECPrefix | 首先索取全文和官方 artifact；若不可得，明确 ECPrefix-inspired：实现 profile 对象、可调 stripes 与 pipeline；高难 | 不把代理实现冒充原系统；调优布局/预取与我们同预算；真实数据不可得则标记限制 |
| EC-Cache any-k | systematic RS/XOR，late binding+可调 hedged 请求数、取消、解码，CPU 分布式对象 pool；中 | 相同字节、节点容量、链路、缓存 admission/eviction；计超发和失败 |
| Cake-like | 按原文 §4、§5、附录 B 双向读取与计算，优先正常 decode；独立代码未确认，复刻标名；中高 | GPU 同预算；追加允许任意非连续 hole 的 no-EC 版本作为更强扩展 |
| Holemiss-like 无 EC | 单洞 selective replay + 同样主动 skip 策略；research PR 或独立 HF；中高 | 使用完全相同的 replay 内核、质量/证据门禁；不故意等待读超时 |
| ECPrefix-inspired + Holemiss/Cake | 独立 greedy 决策及并行 overlap，调优 threshold、允许完整缓存读/局部 replay；高 | 同代码路径/预算，只取消联合 rank/依赖 planner；否决性基线 |

额外对照：Mooncake/LMCache 单副本与同内存选择性复制（允许 hot replication、request coalescing、cache-aware routing、冷热层）；APC 传统最长前缀；整段/后缀重算；全缓存理想立即命中；无编码的 partial retrieval；Oracle（最优固定布局、未来可见，CPU 小状态枚举或优化，不能作为线上方法）。如果压缩可能减少瓶颈，分别在同 BF16 和同压缩表示做对比；不比较我们的 BF16 与对方被强制使用非等质压缩。

Benchmark：两种公开 trace 的到达时间/热度重放、synthetic 热点与均匀、真实 prompt 质量集；分层 cache 加载、512/128 token（也测 16/64/256/512/1024，按实际 engine block 对齐）。单层/全层对象分开；read burst、慢节点、共享链路、慢盘/超时和真正对象 missing 分开。网络带宽例如仿真 1/5/10/25/100 Gbps，RTT 0.05/0.2/1/5ms，服务率/straggler 由 profile 标定；不可说这些是生产测得。对比 0%, 10%, 25%, 50%, 100% redundancy 上限，真实编码按整数 k/r 可行点，统一总缓存容量及保护的逻辑对象数；先固定 cache hits 再允许正常 admission/eviction 做端到端对照。详细指标见下方通用控制。

## 6. 最小可行实验及否决门禁（不执行）

| ID/目的 | 操作步骤 | 自变量与控制 | 因变量/判据 | 估计资源与运行时 |
|---|---|---|---|---|
| A0 正确性、文献门禁 | 取得 ECPrefix full text；固定模型/token；完整 prefill 保存原始 KV；构造一个/两个 hole；测原始 bytes 的 EC 恢复、合法 replay、错误 checksum/版本/late writer 负控 | 1.5B，1K/4K，B=16/128，early/mid/late，全层/单层；同模型/精度/position、相同 kernel | 100% 原始 EC byte match；replay 质量达门禁，负控被拒；否则先修正确性或只做理论/仿真，不开发在线系统 | 单卡 20GB，~1–3 GPU-h，CPU 8–16GB；预估 1–2 人日准备另计 |
| A1 测真实读/重算/解码成本 | 建立独立存储进程、profile read、decode、replay，含 H2D、等待、batch 干扰；记录 timestamps；避免把同步 GPU wall time 当算子时间 | 1.5B 和 4B；4/8/16/32K（显存许可），hole 1/2/4，B=16/128/512，位置/层深，GPU 背景负载；真实单机 I/O 与模拟网络分离 | 成本分布、p50/p95、bytes/ops、健康 TPOT；在合理区间存在可行动机会，假设 H1/H2 否则停 | 单卡 20GB 或 A100 40GB；~4–12 GPU-h，CPU 16–64GB、SSD 视样本选择 20–80GB |
| A2 KILL：理想 oracle 上界 | 用小条带 2–6 数据、1–2 parity；按到达分布和 profile 枚举读/EC/replay；离线 oracle 与调优各 baseline 比 | 等冗余、固定 cache content、相关慢节点/共同 bottleneck、trace arrival；考虑解码/网络队列与重算 interference | 若同 SLO 的 P95/Goodput 上界不达 H3 或收益仅在极端人造情形，停止新 planner；记录边界 | CPU 8–16 核、16–32GB，~1–4 CPU-h；无 GPU |
| A3 KILL：真实小系统 | 在同一 runtime 下对比简单拼接和联合 planner；2 组热点、同机 store 4–6 进程、混合正常/慢分片；计系统 overhead | 两模型可行子集，2–3 个代表带宽/并发点；相同 cache/compute budget、固定 GF code、相同所有 replay 核心 | A2 通过后才做；H4、质量及健康 SLO 门禁；若无稳定独立增益，不实现完整 vLLM 集成 | 1–2 GPU（单卡亦可先测），~8–20 GPU-h；CPU 32–64GB；仿真延迟明确标注 |

上述运行量是建议的探索预算，不是已经测得的执行速度；软件移植耗时不在 GPU-h 中。严格停止规则：ECPrefix 正文显示等价联合机制且无实质差异 → 保留原项目，记录创新不足，等待用户决定是否细化；A0 不安全 → 不以生成质量掩盖；A2 不通过 → 不做 A3；A3 不通过 → 不开发大型系统。

## 7. 完整实验路线（后续阶段，非当前任务）

| 阶段 | 依赖/交付 | 预算预估/停止条件 |
|---|---|---|
| P0 文献与基线可用性 | 当前报告；取得 ECPrefix 全文/代码、Cake 实现细节，确认 pinned Holemiss，锁定模型/环境/trace | 不运行实验；审稿用户批准才开始 |
| P1 真实正确性和 microbenchmark | A0/A1；提供源 bytes、schema、checksum、logits 和 CUDA event/IO 时间；复现 APC、RS/XOR、Holemiss 和 Cake-like | ~5–15 GPU-h；若不正确停；每次记录 seeds/sha/commit |
| P2 Trace 与上界 | A2；校准事件模拟和实际单机 traces，绘制读/解码/replay break-even、不同 redundancy 与负载 Pareto | CPU ~4–12h；若 oracle 缺优势，记录负结论 |
| P3 系统原型 | A3；固定编码布局的 online planner；真实单机 CPU/SSD store 及多实例并发，对照简单拼接 | ~8–20 GPU-h；只在门禁后开发；无优势则不继续 |
| P4 消融与泛化 | rank constraint vs naive、causal-aware vs independent、no hedging/overlap、no GPU priority、估计误差、stride/block、网络与失效域、冗余、独立模型/trace | ~20–60 GPU-h、CPU 16–48h，视门禁缩小组合；公平同版本；至少 3–5 runs |
| P5 论文完整实验 | 多机 CPU cache、真实网络拥塞与独立存储故障域，真实请求重放，健康/异常曲线，复杂度、CPU/GPU/网络/存储开销及失败 cases | 当前仅可提供校准模拟+小型原型；真实跨机资源需另申请，不得冒充规模结果；FAST/NSDI 强调实测 |

## 8. 风险、备选与投稿匹配

| 风险 | 处理 |
|---|---|
| ECPrefix 正文未确认 | 首个阻断点；向作者取全文/代码并比较 read scheduler、stripe/cross-layer 行为。仅摘要不足证明原创 |
| Cake/Holemiss 已近 oracle | 强基线优先；若没有独立增益则保留项目但停止复杂方案 |
| MDS partial 不可解码 | 明确 row-span 检查；不宣传少于 k 解码；固定布局先验证、部分路径由 systematic 或独立局部校验提供 |
| GPU 负载高、读取共同瓶颈 | GPU budget + 保护 decode；计额外流量；共享 NIC 场景不可增加无效 parity |
| Query-Hole 未成熟 | 单洞标准全注意力先行；不支持多洞时将其作为待开发扩展而非假设功能；private write、fallback |
| 质量/版本不一致 | 原始字节 EC 和 request-private replay 严格隔离；负控；重算新版本不得旧码写回 |
| 小规模平台 | 校准仿真用于理论趋势，单机真实 profile 用于 cost；未取得独立节点之前不宣称跨机容错/大规模网络收益 |

会议适配：INFOCOM（真实/校准网络拥塞、rank-constrained 多资源在线调度及性能界）；HPDC（异构 GPU/CPU/存储调度、真实并行性能）；FAST（缓存对象、容量、写放大、读尾部及独立存储故障域）；NSDI（完整端到端 serving/网络系统与真实 workload、可扩展性）。不提供录用保证，论文创新需要在强对照下获得可信结果。

**阶段决策：CONDITIONAL GO，仅保留课题和准备验证。** 重要性 5/5、创新性 3/5（若 ECPrefix 已重叠则再降）、可验证性 4/5、技术可行性 3/5、贡献简洁性 3/5，均为研究判断。先通过 A0/A2 的否决性门禁，不以提出复杂算法本身为成功。

## 资源、数据与环境约束（两种可选设备均按实际可用显存估计）

现有资源：2–4 张每张可用 20GB 的 RTX 4090，或一张 40GB A100；不假定多卡具有 NVLink，不假定 GPU 分布在多台服务器，不假定有 GPUDirect RDMA。多卡显存不能直接相加给一个 TP1 请求使用。先测单卡，随后可用 2–4 卡作为独立服务实例；CPU 存储服务进程可模拟 4–12 个节点，但同机进程共享 PCIe/DRAM/NIC，不是独立机架或网络故障域。最终 FAST/NSDI 的生产集群扩展结论、INFOCOM 的真实网络 tail 结论必须另有真实多节点证据；本资源适合核心假设、小型实测和校准仿真。

### 模型与显存预算

采用标准全因果 Transformer、固定模型版本、BF16 权重及 KV、batch 1 起步；不开启 speculative decoding、sliding window 或混合 SSM。Qwen3 的 thinking mode 固定为非思考或固定模板，不混用。原始 KV 字节数公式为 `2 × 层数 L × KV heads × head_dim × bytes_per_element × tokens`（每 token 包含所有层 K 和 V，不含 allocator/metadata/激活）。

| 模型（实际配置入口） | KV 每 Token | 4K/16K/32K 单序列 KV | BF16 权重粗估 | 使用建议 |
|---|---:|---:|---:|---|
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json)：28 层，2 KV heads，128 head dim | 28 KiB | 0.109 / 0.438 / 0.875 GiB | 约 2.9 GiB | 第一阶段正确性与大量 profile，20GB 足够低并发；输入+输出不超过 32768 |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)：36 层，8 KV heads，128 head dim | 144 KiB | 0.563 / 2.25 / 4.50 GiB | 约 7.5 GiB | 主模型；20GB 先 4K/16K batch1，32K 仅显存实测通过；40GB 更宽裕，原生配置 40960 tokens |
| Llama-3.1-8B-Instruct（模型需遵守许可；采用 Cake §5.1 128KiB/token 参数） | 128 KiB | 0.50 / 2 / 4 GiB | 约 15 GiB | 40GB A100 的跨模型验证；20GB 不强行 32K BF16，必要时短上下文或另列 TP/量化实验 |

这些是张量大小与权重估算，不是实测显存。预留约 25% 可用显存用于激活、CUDA context、临时 buffer、CUDA graph 与 allocator；如果计算前缀+重算需要两份 KV，明确计入两份；单卡峰值以实际采样为准，不允许 OOM 后默默丢失样本。HF eager 完整 Attention 可能物化二次方矩阵，长上下文采用 SDPA/FlashAttention 等成熟内核；参考 FP32 仅小上下文/小张量。

### 数据与工作负载

- [Mooncake 官方 traces](https://kvcache-ai.github.io/Mooncake/index.html)：conversation/tool-agent/synthetic 的公开入口；用真实到达时间和 prefix hashes 做请求重放（核验时间单位、block size、hash 对齐及 trace commit）。
- [vLLM × Mooncake Agent trace](https://vllm.ai/blog/2026-05-06-mooncake-store)：Codex/SWE-bench Pro 会话的公开入口；适合共享前缀、跨轮增长、请求热度与 inter-turn gap；按 session 切分训练/校准/测试，不能让同一 session 泄漏；无法从哈希推断实际文本、节点故障、链路速率。
- 真实文本质量：[LongBench](https://github.com/THUDM/LongBench)、[RULER](https://github.com/NVIDIA/RULER)（下一阶段核对版本、数据许可、任务模板，选择少量长文问答和检索任务）；另选公开多轮 prompt，至少 100 个独立 prompt；长度和输出限制必须适配模型最大上下文。长 trace 仅用于系统仿真，真实文本用于模型质量；不把虚构 trace 称为生产实测。
- 合成 workload：固定随机种子，Zipf 热度、均匀热度、突发/平稳、4K/8K/16K/32K、并发 1/4/8/16 等（大并发若显存不足，只仿真）；热点与故障独立/相关、请求 arrival 使用官方真实时间戳及可解释缩放。显式记录 prefix block 复用与取消条件。

### 后续复现环境（不在本阶段安装或运行）

先记录 OS、CPU/NUMA、DRAM 容量、SSD、PCIe/NIC、nvidia-smi 与 CUDA/driver/PyTorch/transformers/FlashAttention/vLLM/LMCache/Mooncake 的确切版本及模型 revision；创建两个独立环境和目录，禁止共享可变工作树。使用原生 HF/PyTorch 小原型验证非连续 KV replay 的正确性，之后检查 Holemiss CUDA 研究分支；基线可单独复现固定 commit，不把最新主线 API 假设兼容 2025 代码。编码使用可靠现有 GF(2^8) 库，例如 [Intel ISA-L](https://github.com/intel/isa-l)（后续核验平台/许可证/性能），并用优化 XOR/RS 路径；不要手写慢 Python 逐元素 parity 作为最终性能基线。Python 仅可作为 CPU 事件仿真/规划实现，不作为高性能最终解码器。

### 统计与质量控制

- 每个配置至少 3 次独立运行（主要结论 5 次及以上），随机种子固定并交叉、同一 trace 配对；单独 warmup，计入正常在线路径的编码/写回/元数据/缓存淘汰，不能把每次预计算与编码免费化。测 GPU peak、CPU DRAM、网络有效及浪费字节、计算时间和 wall-clock 关键路径。
- p50/p95/p99 TTFT（从入队到首个输出 token）、TPOT（首 token 后平均输出间隔）、端到端 P95/P99、joint SLO goodput（每秒完成且同时满足预注册 TTFT/TPOT 的请求）；SLO 按对照 profile 事先设定，包含正常请求及受影响请求，分开报告，不能只挑选 slow 请求。95% bootstrap CI 以运行/会话作为聚类单位，稀有失效样本不报告不可靠 p99；至少 1000 个受影响请求再作稳定 p99 比较，另报告样本数与 p95。
- 同版本原始 EC 解码输出必须与源 bytes 100% 一致，checksum 拒绝污染、过期、跨 tenant/model/adapter/position/dtype 的 KV。Replay 必须按原位置和完整合法因果依赖计算，不主动近似，但浮点差异允许在预注册数值/任务质量门禁内，测相对 L2、cosine、logits KL、ΔNLL、greedy 首步/多步一致率和任务指标。不能将 64 token 相同冒充完整等价；若需严格 byte identity 则走原始 EC/完整确定性路径，否则不发布共享状态。
- 质量门禁示例（是待用户审核的预注册阈值，不是实测）：同一 BF16 参考与健康无 hole 控制，在 100+ prompt 的固定采样设置下报告 NLL/任务准确率及配对 CI；目标 mean ΔNLL ≤0.01 nats/token、LongBench/RULER 相对同实现健康基线绝对得分差 ≤1 个百分点（用对应指标归一成 0–100），明确低样本时不作非劣结论；greedy 不一致做定位，若发现污染/越权/因果 mask 错误则零容忍、立刻停止。若误差门禁未过，不可通过放宽阈值事后制造优势。

## Phase 2 追加证据 — 2026-12-09

- ECPrefix 的 DOI 已找到，全文与 artifact 未取得。布局、负载均衡和读取细节的研究假设继续待核验。
- PriorityFEC、RISK-KV、ReKV 和 CacheSched 已覆盖各自的 KV 传输/恢复和计算/I/O 协同。创新边界须分别解释可信原始 KV 的可用条件、编码成立条件与原生 replay 的收益条件。
- BF16 执行形状变化会影响贪心解码。本阶段保留 Qwen3-14B 的正确性失败，即使 KV 相对 L2 和 logits KL 通过。影响范围需在更多模型和真实文档中核查。


## 独立候选项目：SparseReplay

2026-12-10建立独立worktree，继承Phase3C归档9fa0a58。保留既有历史，不复用封存组调参，不创建新公开仓库。研究范围与决定性缺口见本目录PAPER_PLAN.md，当前并未放行正式投稿。共享模型通过运行参数引用，不复制权重。


## Phase 3D 独立研究记录

继承主线bf88255的真实实验、代码与失败记录，不复制模型、不新建公开仓库。本分支聚焦排除Host原型因素后的执行成本、原生MSA资格与真实混跑。当前CONDITIONAL GO于收窄问题；成熟基线已升级，但没有新的动态策略或恢复Goodput贡献成立。数据来源及未完成门禁见PHASE3D_REPORT.md与本分支更新后的PAPER_PLAN.md。
