# Phase 3B 稀疏回放

## 实现与门禁

Qwen3 的原始同上下文 BF16 KV 转到按层存储的 256-token 页池。每次回放只复制包含选中槽位的页，引用其余不可变页。按连续洞生成 FA2 的 varlen Query 序列。每段拥有独立页表与前缀长度，右对齐因果遮罩因此与绝对位置一一对应。每层先写入该层全部缺失槽位，再算各个 Query，覆盖相邻洞依赖。CPU 对照逐段用显式遮罩。当前 arena 单流串行借用，CUDA Event 界定下次复用，完整 Decode 会另行物化。

采用完整 retained KV 字节比较、相对同上下文单回放的最坏逐层 KV 相对 L2 <0.05、短 Greedy 4/4 三项先导门禁。随机小 Qwen3 CPU 的五种布局通过，真实 1.7B CPU 640-token 四请求通过，最大逐层相对 L2 约 1.36e−6。

## A100 结果

Qwen3-1.7B、相同 BF16、8K 与 16K、每格一次预热三次正式重复，所有失败格保留。四路异宽的有效 Query 为 144，Padding Batch 执行 256，两个真正 Ragged 路径都执行 144。

| 组合 | 单请求串行 | 宽度分桶 | HF 异宽 Padding | FA2 Gather Ragged | FA2 Paged Ragged |
|---|---:|---:|---:|---:|---:|
| 8K 异宽 | 285.65 ms | 236.89 ms | 138.88 ms | 质量门禁失败，3/4 | **57.63 ms** |
| 16K 异宽 | 199.31 ms | 163.24 ms | 91.91 ms | 100.33 ms | **33.38 ms** |
| 16K 缩减后 | 190.89 ms | 157.06 ms | 86.35 ms | 61.70 ms | **33.24 ms** |

16K 异宽中，Paged 的准备中位 2.24 ms，Gather 为 18.94 ms，后者需要逐层物化各段历史。GPU forward Event 分别为 31.09 与 81.37 ms。与 Dense Padding 的差异同时涉及 backing、注意力内核和形状。16K Paged 把有效 Query 从 144 降至 36 后中位持平，说明单看 Query 数会高估节省。相同 144 Query 的 16K 页式早/晚位置为 33.02/36.45 ms，对应 Gather 43.81/141.19 ms。该位置对照中实际合法读长也随位置增加，反映真实执行代价而非固定 FLOPs 模型。

严格门禁方面，Paged 的 8K 等宽、缩减、靠后布局各出现一条短 Greedy 分叉。16K 等宽的 4 条短输出一致，但其最大逐层相对 L2 达 .0712。两种后端都保留了未选中的 KV。上述失败限制了性能结果的覆盖范围。早晚测试、宽度和位置消融各有少量重复，不外推为生产尾延迟。

16K 异宽 profiler 的 qkv/norm/rope、attention、FFN 组合 CUDA 统计约 18.03/10.28/5.26 ms，CUDA 端活动记录 1,843 条，含内核与传输。真实 HBM 读写、SM occupancy 与 Tensor Core 占用率未采集。公开 Trace 尚未接入同时就绪恢复和共享页，未运行 Cascade 性能对照。

成熟算子使用服务器已装 FlashAttention 2.7.3 的原生分页 varlen 接口，是本项目适配。Holemiss vLLM 和 AsymCache 的官方成套对照待复现。 [FA2 接口](https://github.com/Dao-AILab/flash-attention/blob/v2.7.3/flash_attn/flash_attn_interface.py) · [AsymCache](https://github.com/PKU-DAIR/AsymCache-Artifact)

Nsight Compute 配置了 GA100 的 DRAM 与 SM/Tensor 指标，并对 FA2 Paged 的 NVTX 范围进行实际采集尝试。进程在 160 秒后退出 124，日志为零内核；原始命令和日志已保留。下一条 Gather profile 所需的设备已被其它作业占用。当前可报告 A100 Event 和 profiler 活动记录，无法给出已验证的 HBM 字节数或硬件利用率。
