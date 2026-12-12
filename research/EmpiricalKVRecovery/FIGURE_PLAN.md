# 图表计划

1. 复用 phase3d graph-cost.png：Eager 与 Graph 两模型，注明固定计划及计时范围。
2. 新 conditional-bounds.svg/png：同 fixture 原片/EC 的 Replay 节省和新增 I/O，点/区间只代表重复，非生产总体 CI。
3. 新 logging-cost：原函数 on/仅 logger.disabled/整调用跳过，单位微秒，不能转换成未经实测的 Goodput。
4. 新 capacity-policy：各 Trace、容量、可用性注入分别画直接覆盖、RS、复制及简单成本策略；纵轴命中或解析代理，不是服务吞吐。
5. 新 native arrival 图：校验完成与 admission/commit 的实际时间线，离线事件图不能称新系统 Goodput。
6. 质量轨道图复用 3B 冻结组，仅支持原方法。

禁止将不同模型/引擎/硬件/SLO 的时间拼接成同一排行榜。未测得 HBM/SM 指标不画推测图。

执行状态（2026-12-12）：logging-cost.png、conditional-bounds.png、capacity-policy.png及matched-capacity.png已由raw生成并视觉检查；旧3D图仅按原范围引用。完整native到达时间线未生成，因未采用receipt的全部时间戳未记录，不能补造第5图。


恢复后新增serving-log-control.png，由完整864条正常服务raw自动生成并视觉检查。图分开展示on/off P95 TTFT、Goodput和三个seed配对差的小样本bootstrap区间；没有将其命名为恢复算法收益。
