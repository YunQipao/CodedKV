# Phase 2 环境

2026-12-09 预检。实验主机使用独立项目目录，实际路径和访问配置留在本地交接及私有运行日志。共一张 NVIDIA A100-SXM4-40GB（40960 MiB，首次检查占用 4 MiB，无 GPU 计算进程），驱动 535.104.12，CUDA Toolkit 12.8，PCIe 4.0 ×16。GPU 隶属 NUMA 0。CPU 为 Intel Xeon Platinum 8358、128 个逻辑 CPU、两个 NUMA 域。RAM 503 GiB，首次采样可用 462 GiB。项目卷为 DPC 文件系统，本地临时路径为 overlay；介质未经核实，读数不能标为裸 SSD 带宽。可见两个 mlx5 NIC，尚未测量多机或 RDMA。共享目录中有其他项目，未修改其文件及进程。

项目专用环境只读复用现有站点包。Python 3.12.3，PyTorch 2.7.0a0+7c8ec84dab.nv25.3，Torch CUDA 12.8 且 CUDA 可用，Transformers 4.57.3、NumPy 1.26.4、FlashAttention 2.7.3、safetensors 0.7.0、huggingface_hub 0.36.0；现有环境无 vLLM、FlashInfer、LMCache。项目不修改全局依赖。服务器对 Hugging Face 的 DNS 访问超时。
