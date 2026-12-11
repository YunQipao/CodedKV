# Phase 2 基准口径

## 数据、模型与分组

- 标准全注意力 BF16、TP1、单 GPU。复用服务器已有 Qwen3-1.7B、Qwen3-14B。每次模型运行保存全部配置、Tokenizer 和 safetensors 的 SHA-256；已有模型缺少可映射到上游 commit 的快照元数据，内容清单为 revision。
- Mooncake FAST'25 公开对话 12,031 条和工具/Agent 23,608 条。发布目录提交 1d0e4c7587b57b78a1997be370b349b79828c5dd。时间单位 ms，使用 512-token 完整 block hash 判断共享 prefix。数据无完整文本、稳定会话 ID、链路拥塞和 GPU 负载。首块有大量共享公共前缀，直接按首块无法得到独立 test。跨两份 trace 以出现频率低于 5% 的首段完整 prefix 为分组边界，相同非公共 prefix 绝不拆分；只有公共前缀或无完整块的请求排除。固定种子划分 60/20/20；公共前缀跨分区存在，缓存实例在各分区独立从冷启动。Trace 保持原到达间隔，只选 1K–4K 的前 1000 条合格测试行做小规模回放。 [官方 Trace](https://github.com/kvcache-ai/Mooncake/tree/1d0e4c7587b57b78a1997be370b349b79828c5dd/FAST25-release)
- LongBench 的 Qasper 和 Passage Retrieval EN。ZIP SHA-256 为 5f97abb5457f43a28d7c15526f54ed4fe93a706e94402d16479efb9f23b020a7。按文档内容 SHA-256 分组，在 test 中固定抽样，每任务 6 条。使用发布模板、Qwen3 non-thinking chat template、4K 中间截断、最多 32 greedy tokens、支持 EOS。Qasper 使用规范化 token F1，检索用命中参考段编号的数字占比，两者对参考答案取最大评分。 [LongBench](https://github.com/THUDM/LongBench/tree/main/LongBench)
- 合成系统使用 24 个等长对象、6 个主机 loopback TCP 进程和 64 KiB shard。正常为均匀分布，受影响场景为 Zipf(1.2)、每 8 请求突发一批，固定等效 2 ms 到达间隔；较慢节点注入 8 ms 延时。每方法每场景 5 次，每次 8 warm-up 和 80 测量。每场景内部配对；正常与受影响之间同时变动访问分布，跨场景差值包含此因素。
- Direct Read 存储冗余 0%。同预算对照为 50%：预设热 rank 前 12 个对象各额外一份复制；RS(6,4) 每对象 2 parity / 4 data，原始容量、输入序列及节点配置一致。有效字节、已接收额外字节和维护编码时间有独立记录；容量为 payload 字节。
- 仿真使用测得的本机读、编码与 GPU 成本，每个 warm trace 请求只有一条 64-token stripe 模拟远端读，其余已复用数据视为就绪。保留到达时间，固定生成 8 token，使用 1K 的 GPU cost bucket。固定超时组合与纯 replay 分别共享五个候选超时的搜索预算，在校准集选阈值，在测试集固定。

## 指标、计时及统计

| 指标 | 计算和计时范围 |
|---|---|
| GPU TTFT | 串行请求开始至首个 greedy token ID 返回 CPU，含请求端 KV staging、H2D、恢复/prefill 及模型执行。串行 smoke 的排队为零，Tokenizer 与离线预生成另计。 |
| TPOT / E2E | TPOT 为请求内从第二输出 token 起的逐 token 时间均值。E2E 到最后 token 和设备流同步。 |
| Loopback read | offered 时间至获得完整对象，含 request event loop 等待、RPC、完整性校验及必要解码。后续 drain 另计，已接收 payload 包含响应后到达字节。 |
| ISA-L 编解码 | 原始数据输入 bit ÷ wall seconds，单位 Gbps。kernel 含 ctypes 封装，checked 另外包含缓冲区、SHA-256、矩阵准备与分片选择。记录恢复一个 data shard。 |
| Query-Hole | 记录实际 wall 时间和 CUDA stream elapsed。独立 profiler 汇总 CUDA activity 时间，可能包含重叠活动；token 量只描述工作量。 |
| 内存 | Torch 峰值 allocated/reserved、增量峰值、Linux ru_maxrss，CPU 存储还记录缓冲区估计。 |
| 模型质量 | EC 对同版本原始字节逐字节校验。相对 L2/cosine 汇总所有被检查 KV，mean KL / ΔNLL 对齐原始 greedy 序列 teacher forcing；自由 greedy 一致率另列。 |
| 延迟样本 | 线性分位数；少于 20 条不输出 P95、少于 300 条不输出 P99；成功分位数与失败数并列记录。五次 GPU 样本仅支持探索性 P50。 |
| 吞吐 / SLO | 正式服务吞吐用完成数或 token 数 ÷ wall time；goodput 取同一 TTFT/TPOT SLO 均达标的请求数 ÷ wall time。当前串行 GPU 测试不估计在线服务吞吐、联合 SLO 和 GPU stall。 |

实测单机、故障注入、受控网络仿真、真实 Trace 到达分开标记。当前支持范围不包含跨机 GPU/CPU 传输、RDMA、SSD 介质验真或生产 SLO。

## Phase 2.5 新增批次

Phase 2 结果以 0770247 保留；Phase 2.5 的原始结果单独存放。合成 14B 漂移用历史随机输入和门限，再同时比较无缓存连续 Prefill 与同原始 KV 的匹配 Decode。logit 差在同历史、同词表下度量。会议总结、长文问答与检索用原文档分组的固定配对样本，独立于随机输入压力测试。GPU 优化表以相同 seed、上下文和洞位置配对，V1 与 V0 首 token logits 位级一致才运行重复。样本不足时保留实际 n，报告中位数和配对重采样区间。

存储按 layout seed 隔离 calibration、validation 与 test；对每类负载用相同对象、请求和故障集。50% 冗余比较只涉及 RS(6,4) 和半数热对象双复制。匹配全体对象的任意两节点失效保障使用三复制，成本为 200%。两条持久串行连接每节点，协议每 frame 支持最多 32 个对象键；传输终止确认限于未发送任务撤销和已发帧完整 drain。检测口径沿用 SHA-256。

端到端原型每个对象四个 16-token 全层数据块，另有 64-token 真实未命中后缀。TTFT 从 offered 时间到首 token 同步，包含 I/O、完整性、解码、GPU 排队与回退；SLO 设 TTFT ≤180 ms 且 TPOT ≤45 ms。成功率纳入实际完成与首 token 质量门限，完整质量验证另由 Phase 2.5B 执行。精确读路径需与匹配参考的 logits 逐位一致；走不同合法执行形状的重算/完整 Prefill 的压力样本以首 token 一致作为端到端诊断标记。

仿真读模型以 15% P50/P95 绝对相对误差、5 个百分点成功率误差与 80% 策略对排名一致性作为继续用于系统级 Oracle 的初步门禁；P99 仅当对应成功样本数至少 300 时计算。含 18 个样本的单次实体试验单元主要报告 P50、成功数与 Goodput。存在缺失的阶段与数据域时维持受限使用。

## Phase 3D 统计口径

TTFT为开放环计划offered时刻至客户端首个流式Token观测，包含客户端因engine.step无法即时入队的等待；另存client_queue_ms。TPOT为同请求最后/首Token观测之差除以输出Token数减一，ITL逐相邻Token记录。SLO预定义TTFT≤500ms且平均TPOT≤50ms；Goodput是所有offered中成功且满足联合SLO的请求数除以包含注入间隔与drain的完整观测时间。全部请求计入分母，未接受成功样本过滤。

P50/P95统一numpy.quantile线性插值。早期即时检查用了下取整秩次，最终CSV不沿用该检查近似；没有修改原始数据或SLO。三种子平均Goodput及种子簇bootstrap区间单独列出，只有3簇，属于探索性不确定性，不作为正式尾部结论；加权Goodput与未加权seed_mean_goodput不是同一估计量。没有发布P99。

普通容量是唯一合成4K/8K Prompt、32/128输出、Poisson开环，不是生产Trace。CPU容量来自真实Mooncake Trace的完整前缀哈希及真实模型KV字节，仅记账不含时序。原生混跑仅一组配对功能先导；FINAL_ONLY错误先导的Host TTFT/ITL全部排除，只用25b6191之后重新创建CUMULATIVE参数的记录。普通控制本身有生成分叉，不能将其全部归因于恢复。
