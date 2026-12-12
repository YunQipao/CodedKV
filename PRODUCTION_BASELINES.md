# Phase 3D：成熟基线资格

| 层次 | 实际完成 | 状态/边界 |
|---|---|---|
| 官方定制FA2/MSA | vLLM eb1f068、FA699ab0c，复用原Ninja目标，sm80，8编译进程，成功链接 | Official组件；不是完整论文系统 |
| 绝对因果数学对照 | 24格、4K/16K、B1/B4、16/64/128，最大FP32参考相对L2约0.002292 | 64/128为原组件；16显式64对齐适配并计入gather；未对齐原始失败保留 |
| c_set | 官方源C++/pybind11构建成功 | 组件完成 |
| 运行栈 | 独立venv，继承兼容NVIDIA Torch；POD仅在启用时导入；FA2和本地开发metadata | Adapted；没有修改全局系统、源artifact或共享模型 |
| 普通推理 | 真实v0引擎Paged Decode、512Token Chunked Prefill、Decode CUDA Graph；4请求1K/4K/8K各生成32Token完成 | 功能通过；不同长度组含前缀复用，不把它们当无缓存容量基准 |
| 开放环容量 | 单独新实验，清空缓存，唯一合成4K/8K输入、32/128输出、Poisson到达、三个种子 | 结果与资源记录单独生成；仅正常请求，尚非恢复混跑收益 |
| 完整AsymCache论文复现 | 未完成原论文策略、Adaptive Chunking和真实非连续缓存资格对照 | PARTIAL，不能声称超过AsymCache |
| Holemiss生产CUDA | Draft PR head5c77adf资料和STORE顺序已核查；未部署其作者完整环境 | 本轮完整独立集成未完成；不能据此判断A100不支持，也不影响组件/数值诊断 |
| ECPrefix | DOI及作者公开线索再次核查，未取得完整资料与官方代码 | BLOCKED，仅允许既有Inspired代理标签 |

构建失败：两个FA3目标因缺cutlass/arch/grid_dependency_control.h失败，不是超时，也不是A100不支持证明。2seg API本身仅FA2，本轮选择需要的FA2目标。sm80原始64/128段通过，而16不满足当前CTA边界；不把不正确路径纳入速度对照。官方Python段长度dtype与C++接口也需独立检查，未经数学资格验证的在线多段路径不能自动判通过。

隔离环境补齐了msgspec、outlines/xgrammar、FastAPI、sentencepiece等固定wheel；没有升级全局Torch/CUDA。初期runtime准备脚本重复插入POD guard导致缩进错误，修复为每次从不可变源生成；全部失败日志保留。一次容量启动因第三方顶层scripts包遮蔽而失败，改成脚本绝对路径。它们是本轮工程错误，不是研究负结果。

尚不支持生产恢复Goodput、Holemiss/A100官方资格、跨硬件数值确定性或硬件HBM占用结论。正式比较仍需相同生命周期中的恢复准入与独立质量门禁。

## 新增资格结果

段长度int64负对照在同Q/K/V下产生约0.55057相对数学误差；int32路径约0.0023。官方builder的两处torch.long段长度已在隔离runtime改为torch.int，源码和改动记录可审查。这是接口修复，不是数值新发现。

利用作者test_set_force_nocache接口，1.7B与14B均完成8K、64/128中洞、B1/B4、32Token真实生成，分别10/10个恢复输出与同引擎Full Hit参考一致；实际每格触发28/40层MSA调用，页式生命周期由引擎管理，没有Dense materialize。14B普通Full与Full Hit本身4条中有1条输出不同，匹配参考尤其必要。它们只是功能/确定性先导，不替代新质量非劣效或完整论文性能复现。

无恢复开放环共1296请求，1/2/3req/s各3×48，4/8/16req/s各3×96，全部完成。1req/s TTFT中位约297.5ms、P95约488.7ms；2req/s约346.1/698.9ms；3req/s约532.4/1551.5ms。P95以自动CSV的线性分位数为准，此处取近似。预定义TTFT500ms+平均TPOT50ms联合SLO比例约95.1%、75.0%、46.5%。高负载出现秒级TTFT属于拥塞，不能据此否定恢复机制。未报告不可靠P99。无恢复容量不是新恢复算法收益。

混跑接口另有资格修复：prefill_metadata对新增6个段字段按num_prefills切片。未切片时current pin对混合Decode+Prefill报长度错误，两模型失败均保留。--prefill-metadata-slice与--segment-int32为公开setup的显式适配选项。普通服务与原生单类恢复成功不自动代表混跑成功。首个混跑功能结果的Host时间因FINAL_ONLY参数复用而不可用；以25b6191后的流式结果为准，旧结果只保留Forward结构证据。

最终流式混跑两模型均完成，确认320个Prefill/恢复位置与2个已有Decode位置处于同一个Forward。1.7B正常TPOT约7.96→8.00ms、候选TTFT43.54→52.51ms；14B正常TPOT26.12→26.14ms、候选TTFT89.12→112.28ms。它只有一组配对功能先导，普通无洞控制也有分叉，不是无干扰或质量非劣效证明。


## Phase 3E 资格补充

- 复用已构建 FA2/MSA，无重新编译、无全局依赖修改。新 verified_loading fixture 在四个同机逻辑线程节点上真实传输 BF16 native 页，校验后写入 refcount=1 私有页，接纳集合在 admission 一次性冻结。存储不是跨服务器或生产 Connector。
- 4K单洞、8K双洞、8K逻辑16Token双洞的64窗口适配均实际执行；新严格控制把未加载页写为NaN，生成后须有限。对应匹配Full Hit的短输出仅为功能门禁，不是质量非劣效。
- 小洞适配通过扩展真实计算和数据窗口保持64边界。双16Token逻辑洞会多计算96位置，不能当作高效原生16Query基线；没有隐藏成本或称完整Official复现。
- 新ModelRunner记录确认恢复和普通尾部共Forward：144位置缩到16位置时，必要的Prefill Forward仍存在。与3D独立HF Replay阶段分开解释。
- 官方完整AsymCache策略/Adaptive Chunking、作者Holemiss CUDA端到端和ECPrefix全文均仍不完整；不是已经超过的对照。
- 日志审计：完整函数调用跳过才能省去JSON/payload工作，单纯降低logger级别仍有构造开销。真实历史约30MB日志另做CPU序列化/I/O重放；不能把每调用微秒直接当Goodput增益。关闭日志后的无恢复容量校准和正式恢复开环在GPU共享期间不执行。
- 正式性能资格与功能资格分开；同卡其他任务近饱和时的本轮秒级墙钟仅保留原始记录。没有利用资源争用产生算法收益。


### 续审限制

本轮已收回的原生功能raw没有证明新的TCP入页fixture与既有Decode同Forward；只有必要尾部与恢复同Prefill。旧3D真实混跑证据保留，3E新增--mixed的源适配不等于已收回成功结果。关闭详细日志后容量、正式策略配对、新多洞混批质量仍未完成。主机不可达时不将运行状态或源版本猜作已核验。


### 主机恢复后的最终资格（2026-12-12）

此前未取回的native17-mixed实际退出0，5/5个恢复请求有已有Decode同Forward，5/5个普通128Token输出与匹配Full Hit一致。新收回后总22个目标请求、14个严格毒化检查。旧共享GPU时间仍排除。新增正常服务日志on/off按冻结种子/到达/输入/输出逐格配对，汇总见serving-calibration.csv及serving-log-paired.csv；仅校准，不是新恢复策略Goodput。完整AsymCache/CacheFlow策略比较和Holemiss官方部署仍不完整，不能称已超过。


冻结日志配对最终完成864/864请求、18格、退出0，秒级采样无其他GPU进程。关闭日志的1/2/3req/s加权Goodput为0.9318/1.6021/1.7173，对照on为0.9244/1.5880/1.7622；没有一致大幅提升。3种子只作正常容量校准，无P99和恢复政策结论。432对普通序列3对不同，未升级为新质量或数值机制。
