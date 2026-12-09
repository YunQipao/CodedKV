# 复现 Phase 2

## 环境与输入

使用 Linux、Python 3.12、一个可执行 BF16 的 CUDA GPU、Torch 2.7 和 Transformers 4.57.3。服务器使用已有的 CUDA 12.8 栈。新环境可独立安装 PyTorch wheels，已有兼容环境可用项目 venv 的 .pth 只读引用其 site-packages。运行以下命令时令 PY 指向项目 Python，MODEL_17、MODEL_14 指向本地快照。GPU 默认 CUDA_VISIBLE_DEVICES=0。Qwen3 权重只在自己的缓存配置中使用，运行文件 load 记录的 SHA-256 清单为档案身份。

```bash
export PY=.venv/bin/python
export CODEDKV_PYTHON="$PY"
export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1
COMMIT=$(git rev-parse HEAD)
mkdir -p data results/raw results/processed results/logs vendor
```

下载 [Intel ISA-L v2.31.1](https://github.com/intel/isa-l/tree/c387163fcbca62701d646149564c550c78a4f985)，archive SHA-256 为 e1d5573a4019738243b568ab1e1422e6ab7557c5cae33cc8686944d327ad6bb4。解压至 vendor 后在该目录内执行 make -f Makefile.unx -j 4，设置 CODEDKV_ISAL=vendor/isa-l-2.31.1/bin/libisal.so。官方 Cauchy 矩阵、矩阵逆及 SIMD 数据内核接口在 include/erasure_code.h 定义。XOR 使用全 1 单 parity 行，走同一 SIMD GF 编码内核。项目以 ctypes 调用，未改第三方源代码。第三方 license 随源码或 wheel，项目不再分发第三方源码。

从 [Mooncake FAST25-release](https://github.com/kvcache-ai/Mooncake/tree/1d0e4c7587b57b78a1997be370b349b79828c5dd/FAST25-release/traces) 下载 conversation_trace.jsonl 和 toolagent_trace.jsonl 至 data/，用 smoke-trace-manifest-r3.json 校验哈希。从 [LongBench 数据仓库](https://huggingface.co/datasets/zai-org/LongBench/tree/c2a61c1560e7334323d4fa55f17962a1319210ee) 下载 data.zip，提取 qasper.jsonl 和 passage_retrieval_en.jsonl 至 data/。从 [LongBench 官方仓库](https://github.com/THUDM/LongBench/blob/main/LongBench/config/dataset2prompt.json) 获取模板至 data/longbench-prompts.json。数据和权重不用复制进 Git。

## 正确性、GPU 与存储

```bash
export CODEDKV_ISAL=vendor/isa-l-2.31.1/bin/libisal.so
"$PY" -m unittest discover -s tests -v
bash scripts/launch_model.sh smoke-qwen17-validated "$MODEL_17" local-sha256 "$COMMIT" --cake --profile
bash scripts/launch_model.sh smoke-qwen14 "$MODEL_14" local-sha256 "$COMMIT"
"$PY" -m scripts.bench_coding --library "$CODEDKV_ISAL" --output results/raw/smoke-coding.csv --commit "$COMMIT"
"$PY" -m scripts.bench_storage --library "$CODEDKV_ISAL" --output results/raw/smoke-storage-r2.jsonl --commit "$COMMIT"
"$PY" -m scripts.bench_local_io --directory data --output results/raw/smoke-local-io.jsonl --commit "$COMMIT"
```

每个运行使用独立 run ID。使用 nohup 运行长任务，保留 launch_model.sh 在 results/logs 内记录的实际命令、PID、时间、退出码及控制台。Qwen3-14B 已有门禁失败记录，复跑会根据实测判定是否进入计时。以秒或 ms 度量的端到端 GPU 单请求与 storage-only 指标分别解释。

```bash
"$PY" -m scripts.check_longbench \
  --model "$MODEL_17" --revision local-sha256 --templates data/longbench-prompts.json \
  --dataset data/qasper.jsonl --dataset data/passage_retrieval_en.jsonl --library "$CODEDKV_ISAL" \
  --commit "$COMMIT" --output results/raw/smoke-longbench.jsonl
```

对第二个模型将 MODEL_17 替换为 MODEL_14，输出 smoke-longbench14.jsonl。可用主机上的 Python 包 Mooncake Transfer Engine 0.3.14 做官方 smoke，固定上游 commit e1ea5d31bb5e46ff2df9f90e7c2fbaf52fcdee8c，cp312 x86-64 wheel SHA-256 f685cfab10e64d8e55e075b0c605c1c1eaacd63812d9da2630c196634580c335。在空闲本机端口启动官方 mooncake_master，绑定 127.0.0.1，然后运行以下命令。退出后终止本次启动的 master。此版本可使用 P2PHANDSHAKE，无外部 metadata service。 [官方 quick start](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/getting_started/quick-start.md)

```bash
"$PY" -m scripts.bench_mooncake --address "127.0.0.1:$MOONCAKE_RPC_PORT" \
  --commit "$COMMIT" --output results/raw/smoke-mooncake.jsonl
```

## Trace 与结果

```bash
"$PY" -m src.workloads.mooncake data/conversation_trace.jsonl data/toolagent_trace.jsonl \
  --output results/raw/smoke-trace-manifest-r3.json
"$PY" -m scripts.run_simulator --storage results/raw/smoke-storage-r2.jsonl \
  --model results/raw/smoke-qwen17-r2.jsonl --trace data/conversation_trace.jsonl \
  --trace data/toolagent_trace.jsonl --commit "$COMMIT" --output results/raw/phase2-simulator-r4.jsonl
"$PY" -m scripts.summarize_phase2 --figure results/figures/phase2-smoke.png
```

本次 simulator-r4 实际使用早期已通过的 1K 测量 smoke-qwen17-r2.jsonl。模拟实验复核时应以实际输入版本重跑。图由 matplotlib 3.10.1 生成。processed CSV 从 raw 生成；公开 Git 分支保留代码、研究文档、精简 raw 和汇总。大批次 raw、日志与数据留在本地和实验服务器。
