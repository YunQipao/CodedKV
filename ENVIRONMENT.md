# Phase 2 环境

2026-12-09 预检。实验主机使用独立项目目录，实际路径和访问配置留在本地交接及私有运行日志。共一张 NVIDIA A100-SXM4-40GB（40960 MiB，首次检查占用 4 MiB，无 GPU 计算进程），驱动 535.104.12，CUDA Toolkit 12.8，PCIe 4.0 ×16。GPU 隶属 NUMA 0。CPU 为 Intel Xeon Platinum 8358、128 个逻辑 CPU、两个 NUMA 域。RAM 503 GiB，首次采样可用 462 GiB。项目卷为 DPC 文件系统，本地临时路径为 overlay；介质未经核实，读数不能标为裸 SSD 带宽。可见两个 mlx5 NIC，尚未测量多机或 RDMA。共享目录中有其他项目，未修改其文件及进程。

项目专用环境只读复用现有站点包。Python 3.12.3，PyTorch 2.7.0a0+7c8ec84dab.nv25.3，Torch CUDA 12.8 且 CUDA 可用，Transformers 4.57.3、NumPy 1.26.4、FlashAttention 2.7.3、safetensors 0.7.0、huggingface_hub 0.36.0；现有环境无 vLLM、FlashInfer、LMCache。项目不修改全局依赖。服务器对 Hugging Face 的 DNS 访问超时。

## 运行依赖和实际选择

- 精确原始 KV 和生成验证使用 Qwen3-1.7B、Qwen3-14B 两个已有的全注意力缓存模型。Qwen3-8B 本地模型目录只有配置与 Tokenizer，缺权重 shards，因而使用有完整权重的 14B 样本。所有模型输入以本地文件 SHA-256 清单锁定。
- ISA-L v2.31.1 原生构建成功，使用 gcc 13.3.0 和 NASM；CPU Cauchy RS / XOR 共享库。在没有系统 GNU time 的环境中使用 bash time、/proc 资源统计与 Torch 峰值；没有安装或升级全局依赖。
- 归档 Holemiss 要求 Torch 2.13 / Transformers 5.10.4+。本机可用 Torch 是 2.7 NVIDIA 构建，未证实新版 vLLM 研究分支、flash/driver、connector 的兼容组合。CUDA 12.6 有 Torch 2.13 wheel，单独存在 wheel 不足以验证该组合。
- Mooncake Transfer Engine 0.3.14 Linux cp312 官方 wheel 已通过哈希验证，解包到项目 venv 独立路径。固定使用独立的 localhost master 与私有实验端口，正常读为单机，两客户端位于同一 Python 进程。

## Phase 2.5

在同一 40 GB A100、同一 Torch/Transformers 和 ISA-L 上复跑。服务器将工作副本置于项目项下的隔离子目录，历史分支和原始数据保持独立。CPU 持久连接测试限定在 CPU 96–103，GPU 任务按串行队列运行，启动前查询其他 CUDA 进程。网络间歇出现 SSH connect timeout，一次成功连接后使用有期限的 SSH multiplex，未修改全局环境或其他任务。Qwen3 权重、Tokenizer 和配置继续用文件 SHA-256 内容身份。源模型文件只读复用。未安装 vLLM 或更改系统 CUDA。

## Phase 3A A100

先完成 CPU 与公共 Trace 对照。随后确认主实验机唯一 A100 空闲，在同一张 A100-SXM4-40GB 串行执行 8K/16K 的实体 loopback、匹配批量回放及分层和数值对照。使用独立工作副本和已有 Python 3.12 环境，PyTorch 为 `2.7.0a0+7c8ec84dab.nv25.03`（CUDA 12.8），Transformers 4.57.3，ISA-L v2.31.1。核验 FlashAttention 2.7.3 可导入，本轮模型执行选用 PyTorch SDPA。FlashInfer、vLLM、LMCache 在该隔离环境中不存在。Qwen3-8B 共享目录仍缺权重分片。Qwen3-1.7B 使用已锁定的真实 checkpoint，模型内容身份为 `f31ac250cc2c427f65250bf2785235a57cb3000fb2bf3193b669913d37f90bf4`。质量诊断的 ROUGE wheel 只解包到项目私有的运行依赖，未修改系统包或已有虚拟环境。

## Phase 3B

主机仍为 A100-SXM4-40GB，使用项目隔离的 Python 3.12、NVIDIA PyTorch 2.7 CUDA 12.8、Transformers 4.57.3、FlashAttention 2.7.3 和相同 ISA-L。Qwen3-1.7B、Qwen3-14B 权重按内容清单复用。CUDA 12.8.93 编译器与 Nsight Compute 2025.1.1 可见，硬件计数器授权结果随运行日志记录。保留独立服务器 worktree，目标为串行 CUDA 控制，启动前检查既有 GPU 作业。两项诊断的启动窗口重叠约 18 秒后，启动器增加项目互斥锁。辅助服务器的设备均有在用进程，本阶段未在其上运行 GPU。MultiNews 的临时 Mac 原始下载在上传、大小/哈希验证及服务器分组复算后清理。公开分支仅保存汇总和审计哈希。

## Phase 3D 实测环境补充

主实验设备NVIDIA A100-SXM4-40GB，40960MiB，driver535.104.12。Python3.12.3、NVIDIA Torch2.7.0a0+7c8ec84dab.nv25.3、Transformers4.57.3、FlashAttention2.7.3。CUDA工具链/容器兼容库沿用既有环境，未升级驱动或系统CUDA。独立AsymCache环境复用相同Torch ABI，开发metadata0.9.0.dev0不代表正式发行版；来源git与SHA另列。完整选定依赖见results/phase3d/processed/dependency-versions.json，35个wheel经本地/服务器SHA逐一校验。

实际CPU cgroup配额10核；FA2/MSA增量编译使用8进程并复用约1.1GiB旧缓存，两个FA3缺子模块失败留档。正确性诊断曾与编译共存，不把它们的计时当正式性能。正式Graph与正常服务容量以受控GPU窗口运行，NVML/nvidia-smi进程采样保存在私有resource.jsonl。原子显存注册表允许多个小任务，单元测试验证70+70超预算仅一个准入、30+30均准入；没有全局GPU独占规则。最高Torch reserved约37.40GiB（14B诊断），CPU RSS与每次墙钟见资源CSV。没有累计GPU活跃时长测量；不能把Launcher相加当作活跃计算。
