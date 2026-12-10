# 分页回放执行成本

独立请求的固定页池、4K/8K/16K、Batch 1/4、每请求 1/4/16/64/128 Query，五次执行中保留后四次。模型 Qwen3-1.7B BF16，全部原始历史不动，只改变选中 Query 范围。FA2 原生分页，无 Gather。上下文和请求数量不变时，各种少量 Query 的耗时经常近似平台。16K Batch 1 墙钟中位约 26.3–27.0 ms，Batch 4 约 26.5–28.5 ms。8K 部分格偏高，未据此声明单调关系。

用 4K/8K、Query 1/16 两种 Batch 的中位数训练常数模型，16K 所有非零 Query 作独立配置验证，误差见自动 JSON。它是本机低 Query 区间的经验模型。未在高 Query、跨 GPU、跨模型上验证，不能替代 AsymCache 的完整成本模型。

Query 为零时明确跳过 Forward。记录的零耗时只包含分支计时，不能把它当读取或恢复的免费成本。可验证的增量是消除整个约 26 ms 的 Forward；Parity、校验、传输和正常 Decode 仍另计。 [真实曲线](results/phase3c/figures/cost.png)


补充 CUPTI/PyTorch Profiler，固定16K、Batch4，Query1与128各一次。排除 packed.* 注释范围后，CUDA活动（含少量拷贝）的持续时间总和为12.64/24.90 ms，GEMM/GEMV核为3.01/7.81 ms，Flash核为3.01/8.30 ms。活动数1958/1734，较少Query不一定较少Kernel。CPU cudaLaunchKernel self time约7.88/7.41 ms。这是单次受Profiler扰动的证据，不能与无Profiler墙钟相减估计精确空闲。

首次采集脚本的 kernel_sum_ms 把 packed.* 注释区间也求和了，原始值保留，不能使用；自动summary用原始活动名重新排除这些区间，源脚本已修正。CUDA区间求和不是活跃时间并集。Profiler墙钟46.43/42.35 ms，显著扰动未Profile约27 ms。结果提示小Query平台可能含较大Host/Launch固定成本，不能据此宣称GPU硬件的固有阶梯。需要成熟引擎/CUDA Graph和单层隔离对照后才可升级为普适执行成本规律。无HBM/Occupancy/SM/Tensor Core计数器新结果。
