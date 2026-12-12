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

## Phase 2.5

使用 phase2.5 分支及各运行记录中的 commit。本阶段输出目录是 results/phase2_5，原始实验批次与 Phase 2 隔离。以下命令需在支持 Python 3.12、PyTorch 2.7 CUDA、Transformers 4.57.3 的项目环境执行。MODEL_17、MODEL_14 为已有 Qwen3 权重目录，PY 为项目 Python，CODEDKV_ISAL 为本机 ISA-L v2.31.1 libisal.so，COMMIT 为本次代码 SHA。GPU 实验使用同一张卡时应串行运行。每次产生唯一输出名，保留原命令的退出码、开始/结束时间与 stdout/stderr。

```bash
mkdir -p results/phase2_5/raw results/phase2_5/logs
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
R=results/phase2_5/raw
"$PY" -m unittest discover -s tests -v
"$PY" -m scripts.phase25_drift --model "$MODEL_14" --backend sdpa --dtype bf16 \
  --commit "$COMMIT" --output "$R/drift-14-sdpa.jsonl" --logits "$R/drift-14-sdpa-logits.npz"
"$PY" -m scripts.phase25_drift --model "$MODEL_14" --backend eager --dtype bf16 \
  --commit "$COMMIT" --output "$R/drift-14-eager.jsonl"
"$PY" -m scripts.phase25_drift --model "$MODEL_17" --backend sdpa --dtype fp32 \
  --commit "$COMMIT" --output "$R/drift-17-fp32.jsonl"
"$PY" -m scripts.phase25_gpu --model "$MODEL_17" --profile --commit "$COMMIT" --output "$R/gpu.jsonl"
"$PY" -m scripts.phase25_storage --library "$CODEDKV_ISAL" --commit "$COMMIT" --output "$R/storage.jsonl"
"$PY" -m scripts.phase25_e2e --model "$MODEL_17" --library "$CODEDKV_ISAL" \
  --commit "$COMMIT" --output "$R/e2e.jsonl"
"$PY" -m scripts.phase25_sim --storage "$R/storage.jsonl" --commit "$COMMIT" --output "$R/sim.jsonl"
"$PY" -m scripts.phase25_summary --figure results/phase2_5/figures/performance.png
```

自然文本的 Qasper、Passage Retrieval EN 和 QMSum 从前述固定 LongBench ZIP 提取。第三项 SHA-256 为 e992f5157679b0c1ca281d0da19d1a8b3496117630ae639c9683ed3dab029113。对两个模型分别运行：

```bash
"$PY" -m scripts.phase25_quality --model "$MODEL" --templates data/longbench-prompts.json \
  --dataset data/qasper.jsonl --dataset data/passage_retrieval_en.jsonl --dataset data/qmsum.jsonl \
  --commit "$COMMIT" --output "$R/quality-$(basename "$MODEL").jsonl"
```

大批 JSONL、完整 logits NPZ 和运行日志均为私有实验留档，公开分支提供摘要、导出文件和完整性清单。后续复刻以每个 raw 文件顶部的 commit 和模型 manifest 为准。


端到端原批次 18 分钟超时，补跑相同 test layout 的末两种策略，使用相同代码与配置，仅筛选布局和方法，生成独立 e2e-resume.jsonl。合并脚本验证模型身份、代码、故障场景、每格样本数和唯一键。原始超时记录保持原样。

```bash
"$PY" -m scripts.phase25_merge --input "$R/e2e.jsonl" --input "$R/e2e-resume.jsonl" \
  --output "$R/e2e-assembled.jsonl"
"$PY" -m scripts.phase25_gpu_sim --storage "$R/storage.jsonl" --e2e "$R/e2e-assembled.jsonl" \
  --commit "$COMMIT" --output "$R/gpu-sim.jsonl"
```

定向补跑可用 configs/phase25_e2e_resume.json。它固定测试布局 417 和原阈值，保留原模型、代码和统一工作负载，仅保留待执行的两个方法。命令增加 --config configs/phase25_e2e_resume.json，输出改为 e2e-resume.jsonl。

## Phase 3A

在项目目录和现有隔离环境执行，原始文件由操作者选择保存位置。依赖用 Phase 2.5 同一 Torch/Transformers 和 ISA-L。历史输入使用 `e2e-assembled.jsonl`；运行命令需指定当前源码或归档对应提交。原始 JSONL、失败日志和模型清单留在本地与实验机的研究目录。

```bash
export PYTHONPATH=.
python -m scripts.phase3a_opportunities --source "$HISTORY" --output "$RUN/history.jsonl" --commit "$CODE_SHA"
python -m scripts.phase3a_prefix_trace --commit "$CODE_SHA" --output "$RUN/prefix.json" "$CHAT_TRACE" "$TOOL_TRACE"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m scripts.phase3a_reference --library "$ISAL" --output "$RUN/reference.jsonl" --commit "$CODE_SHA"
CUDA_VISIBLE_DEVICES= python -m scripts.phase3a_replay_bench --model "$QWEN17" --device cpu --threads 2 --context 256 --numerical --output "$RUN/numeric.jsonl" --commit "$CODE_SHA"
CUDA_VISIBLE_DEVICES= python -m scripts.phase3a_replay_bench --model "$QWEN17" --device cpu --threads 2 --context 512 --output "$RUN/batch.jsonl" --commit "$CODE_SHA"
CUDA_VISIBLE_DEVICES= python -m scripts.phase3a_replay_bench --model "$QWEN17" --device cpu --threads 2 --context 256 --style ragged --repeats 3 --output "$RUN/ragged.jsonl" --commit "$CODE_SHA"
CUDA_VISIBLE_DEVICES= python -m scripts.phase3a_cascade_check --output "$RUN/cascade.json" --commit "$CODE_SHA"
python -m scripts.phase3a_summarize --history "$RUN/history.jsonl" --reference "$RUN/reference.jsonl" --numeric "$RUN/numeric.jsonl" --cascade "$RUN/cascade.json" --trace "$RUN/prefix.json" --batch "$RUN/batch.jsonl" --ragged "$RUN/ragged.jsonl" --output "$RUN/summary.json"
```

仅在空闲独占 GPU 上先做 8K/16K 物理 pilot，再跑扩大后的配对样本。相同方法族的固定/延迟版本共用校准锁定的阈值。若缺某次运行，从汇总命令省略可选项 `--batch` 或 `--ragged`。以下为 GPU 路径。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 900 python -m scripts.phase3a_live --config configs/phase3a_live.json --library "$ISAL" --model "$QWEN17" --commit "$CODE_SHA" --output "$RUN/live.jsonl"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 360 python -m scripts.phase3a_replay_bench --model "$QWEN17" --context 8192 --context 16384 --output "$RUN/replay.jsonl" --commit "$CODE_SHA"
```

### A100 续跑与汇总

首轮使用原 `phase3a_live.json`，代码为 `b9d555b`。配对续跑用 `08de3c6` 与 `phase3a_paired.json`，每种负载单独结束预热，三颗测试布局种子互相独立。相同方法族共享独立校准后的阈值。两种执行须分别汇总。单卡依次执行，与其他作业共享的 GPU 不用于计时。保留退出状态，CUDA Event 和墙钟以各自口径记录。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 900 python -m scripts.phase3a_live --config configs/phase3a_paired.json --library "$ISAL" --model "$QWEN17" --commit "$CODE_SHA" --output "$RUN/paired.jsonl"
python -m scripts.phase3a_live_summary --source "$RUN/paired.jsonl" --output "$RUN/paired-by-seed.json"
python -m scripts.phase3a_gpu_report --source "$RUN/paired.jsonl" --output "$RUN/paired-aggregate.json"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 360 python -m scripts.phase3a_replay_bench --model "$QWEN17" --context 8192 --context 16384 --matched --repeats 3 --commit "$CODE_SHA" --output "$RUN/replay-matched.jsonl"
python -m scripts.phase3a_replay_stats --source "$RUN/replay-matched.jsonl" --output "$RUN/replay-matched.json" --figure "$RUN/replay-matched.png"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 240 python -m scripts.phase3a_progressive_bench --model "$QWEN17" --context 8192 --hole 64 --group 4 --group 8 --repeats 3 --commit "$CODE_SHA" --output "$RUN/progressive.jsonl"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 360 python -m scripts.phase3a_replay_bench --model "$QWEN17" --context 2048 --context 8192 --numerical --commit "$CODE_SHA" --output "$RUN/numeric-gpu.jsonl"
```

真实文本只跑预注册开发集中的 3 个独立组 / 任务。LongBench 的 QMSum scorer 使用 `rouge==1.0.1`，wheel SHA-256 为 `28d118536e8c774dc47d1d15ec266479b4dd0914c4672ce117d4002789bdc644`。其余依赖复用隔离环境，绘图另需 Matplotlib。质量命令里的四个历史结果文件分别指向 Phase 2 与 2.5 各模型归档，路径由操作者指定。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 330 python -m scripts.phase3a_quality_dev \
  --model "$QWEN17" --dataset "$QASPER" --dataset "$PASSAGE" --dataset "$QMSUM" \
  --templates "$LONG_BENCH_TEMPLATES" \
  --history "$PHASE2_QWEN17" --history "$PHASE2_MODEL2" \
  --history "$PHASE25_QWEN17" --history "$PHASE25_QWEN14" \
  --commit "$CODE_SHA" --output "$RUN/quality-dev.jsonl"
```

遇到 2K 填充误差，保持相同 seed 6144、输入和 16-token 中洞，对照不同注意力实现及 dummy Query 位置。数值定位产生每层 K/V 和误差坐标的原始数据。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 240 python -m scripts.phase3a_shape_diagnose --model "$QWEN17" --context 2048 --repeats 3 --commit "$CODE_SHA" --output "$RUN/shape-2k.jsonl"
python -m scripts.phase3a_control_stats --progressive "$RUN/progressive.jsonl" --numeric "$RUN/numeric-gpu.jsonl" --quality "$RUN/quality-dev.jsonl" --output "$RUN/control-stats.json"
```

同权重 FP32 与 BF16 Math 的目标对照可在空闲 A100 上分别运行。正式开发集比较的第二个模型用 `QWEN14` 替换 `QWEN17`，其余参数保持一致。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 120 python -m scripts.phase3a_shape_diagnose --model "$QWEN17" --context 2048 --width 16 --width 32 --width 128 --repeats 2 --dtype fp32 --backend sdpa --commit "$CODE_SHA" --output "$RUN/shape-fp32.jsonl"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 120 python -m scripts.phase3a_shape_diagnose --model "$QWEN17" --context 2048 --width 16 --width 32 --width 128 --repeats 2 --backend sdpa_math --commit "$CODE_SHA" --output "$RUN/shape-math.jsonl"
```

对照汇总可接收多个 `--quality` 或 `--shape`。可按 `results/phase3a/a100-raw.sha256` 检查私有归档的原始文件内容。

## Phase 3B

运行前选择空闲设备。CUDA 路径依赖实际验证的 PyTorch CUDA 12.8、Transformers 4.57.3、FlashAttention 2.7.3。CPU fixture 无需 FlashAttention。ISA-L 使用已安装的项目副本。每条命令设置 `CODE_SHA`、`RUN`、模型内容目录、输出文件和独占空闲 GPU，记录种子、进程生命周期与 stdout/stderr。原始文件保存在私有运行目录。

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 timeout 60 python -m scripts.phase3b_paged --device cpu --commit "$CODE_SHA" --output "$RUN/fixture.jsonl"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 timeout 300 python -m scripts.phase3b_paged --model "$QWEN17" --device cpu --context 640 --case wide --decode 2 --repeats 2 --commit "$CODE_SHA" --output "$RUN/cpu-paged-real.jsonl"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 300 python -m scripts.phase3b_paged --model "$QWEN17" --context 8192 --context 16384 --profile --commit "$CODE_SHA" --output "$RUN/gpu-paged.jsonl"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 240 python -m scripts.phase3b_mechanism --model "$QWEN17" --seed 6144 --seed 6151 --commit "$CODE_SHA" --output "$RUN/gpu-mechanism.jsonl"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 180 python -m scripts.phase3b_shape_control --model "$QWEN17" --commit "$CODE_SHA" --output "$RUN/gpu-shape-control.jsonl"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 300 python -m scripts.phase3b_mixed --model "$QWEN17" --device cuda --context 4096 --offers 16 --interval-ms 60 --commit "$CODE_SHA" --output "$RUN/gpu-mixed.jsonl"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 timeout 150 python -m scripts.phase3b_parity --library "$ISAL" --commit "$CODE_SHA" --output "$RUN/parity.jsonl"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 timeout 150 python -m scripts.phase3b_capacity --library "$ISAL" --trace "$MOONCAKE_TOOL_TRACE" --commit "$CODE_SHA" --output "$RUN/capacity.jsonl"
python -m scripts.phase3b_summary --input "gpu-paged=$RUN/gpu-paged.jsonl" --input "parity=$RUN/parity.jsonl" --output "$RUN/summary.json" --figure "$RUN/parity.png"
```

`phase3b_quality_split` 校验作者版 MultiNews 两个同版本对齐文件，输出含开发清单及封存哈希。先执行 `--plan-only`，可加 `--task qasper` 等分别运行而不改目标组。1.7B 与 14B 用同样的 40 个封存组，使用 `--backend fa2_paged` 评估页式恢复。结果用同历史 logits 和任务分做配对文档 bootstrap；每个任务的两个参考均须单独通过。ROUGE 按 Phase 3A 的独立依赖路径安装。

```bash
python -m scripts.phase3b_quality_split --source "$MULTINEWS_SOURCE" --target "$MULTINEWS_TARGET" --output "$RUN/multinews-plan.json"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 480 python -m scripts.phase3b_quality_eval \
  --qasper "$QASPER" --passage "$PASSAGE" --news-source "$MULTINEWS_SOURCE" --news-target "$MULTINEWS_TARGET" \
  --templates "$LONG_BENCH_TEMPLATES" --history "$PHASE2_QWEN17" --history "$PHASE2_MODEL2" \
  --history "$PHASE25_QWEN17" --history "$PHASE25_QWEN14" --model "$QWEN17" \
  --split test --task qasper --backend fa2_paged --commit "$CODE_SHA" --output "$RUN/quality17-qasper.jsonl"
```

`--resume` 可接续同封存选择、同模型内容清单和同后端的私有质量 JSONL。只有已有四臂均完成的文档组会被重用，原始超时和部分输出保留。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 300 python -m scripts.phase3b_coded_e2e --model "$QWEN17" --library "$ISAL" --commit "$CODE_SHA" --output "$RUN/coded-e2e.jsonl"
```

较低 offered 速率试验用 `--interval-ms 480 --recovery-fraction .125`。无修复配对对照用 `--recovery-fraction 0 --policy fixed_batch`，其余输入种子、到达间隔、请求数及生成长度不变。

固定 Q/K/V 的 FP64 数学对照使用下列命令。Nsight Compute 采集时使用 `--nvtx` 和 `phase3b_fa2_paged/` 或 `phase3b_fa2_gather/` 范围，需拥有性能计数器权限。采集的内核样本与未受 profiler 扰动的性能实验分开。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 timeout 160 python -m scripts.phase3b_attention_probe --model "$QWEN17" --commit "$CODE_SHA" --output "$RUN/gpu-attention-probe.jsonl"
```

多进程发起控制试验时，GPU 启动器应在同一项目锁上用 `flock -n` 保持文件描述符直至子进程退出，然后在持锁内核查其它设备作业。单次命令可以直接串行执行。

## Phase 3C

沿用当前 PyTorch/Transformers/FA2/ISA-L 环境，CODE_SHA 是本轮源提交。预算启动器按实际 GPU 空闲显存及预计峰值和余量准入，默认允许与其他进程共享；显存预算是规划上界而非 CUDA 硬限制。需要精确时间对比时显式指定 --isolated，所有实际样本的并发进程留在资源 JSONL。

```bash
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 python -m scripts.phase3c_budget --peak-mib 22000 --margin-mib 2048 --log "$RUN/resources.jsonl" -- timeout 240 python -m scripts.phase3c_probe --model "$QWEN17" --mode geometry --commit "$CODE_SHA" --output "$RUN/geometry.jsonl"
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 python -m scripts.phase3c_budget --peak-mib 22000 --isolated --log "$RUN/cost-resource.jsonl" -- timeout 240 python -m scripts.phase3c_probe --model "$QWEN17" --mode cost --commit "$CODE_SHA" --output "$RUN/cost.jsonl"
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 python -m scripts.phase3c_packed_geometry --model "$QWEN17" --commit "$CODE_SHA" --output "$RUN/packed.jsonl"
CUDA_VISIBLE_DEVICES= python -m scripts.phase3c_capacity --library "$ISAL" --trace "$MOONCAKE_TOOL_TRACE" --commit "$CODE_SHA" --output "$RUN/capacity.jsonl"
```

几何 14B 补充组把 QWEN17 改为 QWEN14，峰值计划为 33000 MiB，余量按实际设备可用容量判断。新方法没有在历史封存测试组上调参。当前只完成随机 Token 门禁，真实文本和跨模型家族应有独立后续协议。

Phase 3C 明确取代上一段历史 `flock` 全局设备互斥建议。历史脚本保留用于审计；新任务均通过可配置显存准入，不要求 GPU 完全空闲。--isolated 仅用于短时严格性能窗口，不是所有任务的默认要求。准入检查不保证其它非合作进程之后不会增加显存；资源采样与超时日志用于发现争用。

```bash
python -m scripts.phase3c_budget --peak-mib 35500 --log "$RUN/text-resource.jsonl" -- timeout 300 python -m scripts.phase3c_text --model "$QWEN14" --source "$QASPER" --history "$PRIVATE_HISTORY" --commit "$CODE_SHA" --output "$RUN/text14.jsonl"
MPLCONFIGDIR="$RUN/mpl" python -m scripts.phase3c_summary --input "$RUN" --output results/phase3c
```

新文本诊断选择前未查看输出，以固定 hash 顺序排除已有 quality 记录的文档键，记录输入源 SHA 与具体文档组。它是新增开发诊断，不替代既有六个模型任务组合的封存协议，也不作为新非劣效结论。


跨模型家族只适配 full-attention Mistral（sliding_window必须None）；真正packed Paged仍仅支持Qwen3。先执行 tests.test_phase3c_architecture 的小模型数学/负对照再运行GPU。缓存中Mistral的AutoTokenizer因缺慢版SentencePiece材料失败，原失败保留。重跑显式 --tokenizer-impl native-json 使用完整原生tokenizer.json，不修改共享缓存；这是独立开发诊断，不能冒充原官方端到端tokenizer路径。

```bash
CODEDKV_ISAL="$ISAL" OMP_NUM_THREADS=2 python -m unittest tests.test_coding tests.test_phase25_sim tests.test_phase25_transport tests.test_phase25_workspace tests.test_phase3b_recovery tests.test_slot tests.test_phase3c_architecture -v
python -m scripts.phase3c_probe --model "$MISTRAL" --mode geometry --commit "$CODE_SHA" --output "$RUN/mistral-geometry.jsonl"
python -m scripts.phase3c_text --model "$MISTRAL" --tokenizer-impl native-json --source "$QASPER" --history "$PRIVATE_HISTORY" --commit "$CODE_SHA" --output "$RUN/mistral-newtext.jsonl"
python -m scripts.phase3c_budget --peak-mib 23000 --isolated --log "$RUN/profile-resource.jsonl" -- timeout 150 python -m scripts.phase3c_profile --model "$QWEN17" --commit "$CODE_SHA" --output "$RUN/profile.jsonl"
```


```bash
python -m scripts.phase3c_budget --peak-mib 30000 --isolated --log "$RUN/boundary-resource.jsonl" -- timeout 180 python -m scripts.phase3c_probe --model "$QWEN17" --mode cost --contexts 16384 --widths 256 512 1024 --commit "$CODE_SHA" --output "$RUN/boundary.jsonl"
```

自动summary保留低Query原测试域2.29%与扩展域15.11%两种误差，不得隐去大Query后重新报告全范围模型精度。原模型的校准输入没有变。

## Phase 3D

CODE_SHA锁定实验源提交；MODEL路径、MSA源码、旧BUILD_CACHE、ISAL、Trace和QASPER路径均由环境变量提供，不在公开仓库保存连接配置。历史Graph组9b33279算法锚点与当时26484e5运行树仅启动器差异需分开记录；后续直接使用原始meta中的commit。

```bash
python -m scripts.phase3d_budget --state-dir "$RUN/admission" --peak-mib 30000 --isolated --log "$RUN/resource.jsonl" -- timeout 900 python -m scripts.phase3d_graph --model "$MODEL17" --commit "$CODE_SHA" --context 8192 --batch 4 --profile --trace-dir "$RUN/traces" --output "$RUN/graph.jsonl"
python -m scripts.phase3d_budget --state-dir "$RUN/admission" --peak-mib 36000 --isolated --log "$RUN/resource14.jsonl" -- timeout 900 python -m scripts.phase3d_graph --model "$MODEL14" --commit "$CODE_SHA" --context 4096 --batch 1 --output "$RUN/graph14.jsonl"
python -m scripts.phase3d_numerical --model "$MODEL17" --source "$QASPER" --history "$PRIVATE_HISTORY" --only-case random-6144 --commit "$CODE_SHA" --output "$RUN/exact-historical.jsonl"
python -m scripts.phase3d_history --model "$MODEL17" --source "$QASPER" --history "$PRIVATE_HISTORY" --commit "$CODE_SHA" --output "$RUN/history.jsonl"
python -m scripts.phase3d_elimination --model "$MODEL14" --library "$ISAL" --context 8192 --batches 1 --input-seed 20737 --repeats 3 --methods originals partial_ec all_ec hedge normal hot_replica triple_replica --commit "$CODE_SHA" --output "$RUN/elimination14.jsonl"
python -m scripts.phase3d_capacity --trace "$CONVERSATION_TRACE" "$TOOLAGENT_TRACE" --kv-bytes 114688 --gib 4 16 64 --frequency 0 .01 1 --seeds 417 613 829 --commit "$CODE_SHA" --output "$RUN/capacity17.jsonl"
python -m scripts.phase3d_msa --source "$MSA_SOURCE" --build "$BUILD_CACHE" --commit "$CODE_SHA" --output "$RUN/msa.jsonl"
```

14B容量账本将kv-bytes设163840。数值跨家族Mistral显式native-json Tokenizer，Paged Forward仍仅Qwen3。新开发诊断与既有封存集隔离；不运行封存集调参。所有输出文件要求新路径，不能覆盖历史。

复用原CMake/Ninja目录，设置VLLM_CUTLASS_SRC_DIR、FLASH_MLA_SRC_DIR、VLLM_FLASH_ATTN_SRC_DIR指向已核验源，TORCH_CUDA_ARCH_LIST=8.0；CMake compile pool=8，ninja -j8，目标_C、_moe_C、cumem_allocator、_vllm_fa2_C、_flashmla_C。不重建已完成目标；2seg不依赖FA3。根据实际CPU cgroup与磁盘调整预算，本轮FA2/MSA成功构建约19分钟，不使用短窗口强制中断。

运行环境组装见scripts/phase3d_asymcache_setup.py；固定wheel清单及SHA保留于私有实验日志/公开来源清单。安装仅在新venv，使用与编译相同的Torch ABI；本地metadata为0.9.0.dev0开发标识，不冒充正式发行版。POD关闭，使用FA2。第三方顶层scripts包可能遮蔽namespace，运行服务基准使用文件路径：

```bash
VLLM_USE_V1=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_FLASH_ATTN_VERSION=2 VLLM_USE_POD_ATTN=0 "$ASYM_PYTHON" scripts/phase3d_serving.py --model "$MODEL17" --commit "$CODE_SHA" --offers 96 --rates 4 8 16 --output "$RUN/capacity.jsonl"
CODEDKV_ISAL="$ISAL" OMP_NUM_THREADS=2 python -m unittest tests.test_coding tests.test_slot tests.test_phase3b_recovery tests.test_phase3d_static tests.test_phase3d_capacity tests.test_phase3d_budget -v
MPLCONFIGDIR="$RUN/mpl" python -m scripts.phase3d_summary --input results/phase3d/raw --output results/phase3d/processed
python -m scripts.phase3d_capacity_summary --root .
python -m scripts.phase3d_physical_summary --root .
```

GPU原子准入按峰值预留，允许同卡多个小任务；只在短暂注册表更新持锁，不是设备全局互斥。观察使用量加项目承诺是保守双计数，可能拒绝本可运行的组合；不是CUDA硬限额。正式性能使用isolated并采样其他进程。Graph捕获、设置成本、稳态、Event及活动并集分开。

原生恢复资格使用隔离runtime并显式启用setup的--segment-int32（修复已由数学负对照证实的段长度类型不匹配）。本轮只资格验证64/128对齐洞，不把任意短段自动判安全：

```bash
VLLM_USE_V1=0 "$ASYM_PYTHON" scripts/phase3d_native_replay.py --model "$MODEL17" --commit "$CODE_SHA" --output "$RUN/native17.jsonl"
VLLM_USE_V1=0 "$ASYM_PYTHON" scripts/phase3d_native_replay.py --model "$MODEL14" --memory-fraction .90 --commit "$CODE_SHA" --output "$RUN/native14.jsonl"
VLLM_USE_V1=0 "$ASYM_PYTHON" scripts/phase3d_native_mixed.py --model "$MODEL17" --commit "$CODE_SHA" --output "$RUN/native-mixed17.jsonl"
python -m scripts.phase3d_serving_summary --root .
```

正常服务高负载4/8/16req/s用96请求；补充低负载1/2/3用48请求。它是容量探索，不能称恢复算法Goodput验证。源脚本固定三个种子、500ms/50ms联合SLO，封存质量数据未用于阈值调整。

真正混跑还需setup的--prefill-metadata-slice，裁剪六个新增字段到Prefill子批次；修复前错误日志保留。最终混跑脚本25b6191之后强制重新创建CUMULATIVE参数，并同时记录引擎及Host TTFT/TPOT，若只得到FINAL_ONLY则硬失败，不发布伪零ITL。

最终派生表还可执行phase3d_native_summary和phase3d_resource_summary。后者明确排除FINAL_ONLY先导的性能用途，保留其资源消耗。成功编译的二进制复制到项目持久依赖目录并逐字节SHA验证，运行环境改用持久副本，原Ninja缓存保留用于增量构建；不依赖操作系统长期保留临时目录。源码、二进制与wheel哈希分别记录，不提交二进制。


## Phase 3E

先读取 configs/phase3e.json 及 phase3e_protection_v2.json。模型/环境沿用3D不可变pin；本轮native日志开关只作用于本进程，不改官方源或全局依赖。以下路径由本机私有环境设置，不在公开仓库保存连接配置。

```bash
# 项目根目录；BASE_PY为已有基础环境，ASYM_PY为3D原生隔离环境
$BASE_PY scripts/phase3e_bounds.py --raw results/phase3d/raw --out results/phase3e/processed
$BASE_PY scripts/phase3e_protection.py --trace "$CONVERSATION_TRACE" --trace "$TOOLAGENT_TRACE" --output "$NEW_OUTPUT" --gib 4 16 64 --seeds 417 613 829 --frequency 0 .1
# native环境存在第三方scripts包，使用脚本绝对路径，不用 -m scripts
$ASYM_PY "$PROJECT/scripts/phase3e_native.py" --model "$MODEL17" --revision "$MODEL_SNAPSHOT_SHA" --commit "$CODE_COMMIT" --output "$NEW_OUTPUT" --context 8192 --two-holes --memory-fraction .16
$BASE_PY scripts/phase3e_analyze.py --root results/phase3e --figures
$BASE_PY -m unittest tests.test_phase3e_loading -v
```

性能资格要求原子准入和可控干扰；.16是本轮共享GPU功能配置，不是正式容量或通用推荐。逻辑16Token洞需显式 --hole-width 16，其额外窗口进入meta；--split-delay-ms 200是合成第二洞到达资格，不代表生产频率。实际命令/资源和退出码保存在私有logs，派生表与哈希可公开。

日志审计通过 phase3e_logging.py 对运行栈 scheduler.py 的AST函数执行CPU测量；phase3e_log_replay.py 重放历史JSON仅测序列化/日志I/O。二者不包括GPU服务。所有输出以x模式拒绝覆盖；重跑用新目录，保留失败。bounds/analyze的派生文件允许重新生成，原raw不改。

新质量协议 configs/phase3e_quality_unrun.json 仅为未执行草案，尚需审计历史文档排除和冻结数据哈希，不能称已完成预注册质量测试。


### Phase 3E 配对补齐及审计

先冻结configs/phase3e_protection_v3.json。补齐已缺布局，不重复seed417，不改热度阈值。新raw输出必须使用新文件：

```bash
python3 scripts/phase3e_protection.py --trace "$CONVERSATION_TRACE" --trace "$TOOLAGENT_TRACE" --output "$NEW_OUTPUT" --protections direct replica3 rs64 --gib 4 16 64 --seeds 613 829 --frequency 0 .1
python3 scripts/phase3e_analyze.py --root results/phase3e --figures
python3 scripts/phase3e_evidence.py --root results/phase3e --figures
python3 -m unittest tests.test_phase3e_loading tests.test_phase3e_protection -v
```

证据审计包含kv_bytes身份键、完整单元唯一性、匹配布局、已采用页的验签顺序及明确的同Forward Decode。旧raw没有所有未采用receipt的完整时间戳，不能自动生成完整迟到时间线。三布局min/max不是总体置信区间；所有CPU图不代表Goodput。分析/图表可重新生成，raw不可覆盖。


### Phase 3E 正常服务日志配对与重新校准

以下仅正常请求，没有恢复策略收益或质量NI结论。沿用configs/phase3e.json的logging_pair种子、顺序、48条请求及SLO；实际异步传输混跑资格由独立native17-mixed原始记录提供。日志完整调用只在当前进程内替换，原调度功能不修改。

```bash
# 先使用phase3d_budget原子显存准入；正式窗口要求--isolated
OMP_NUM_THREADS=2 "$ASYM_PY" "$PROJECT/scripts/phase3e_serving.py" --model "$MODEL17" --revision "$MODEL_SNAPSHOT_SHA" --commit "$CODE_COMMIT" --offers 48 --seeds 31011 31029 31043 --rates 1 2 3 --output "$NEW_RUN/result.jsonl"
python3 scripts/phase3e_serving_summary.py --source "$NEW_RUN/result.jsonl" --resources "$NEW_RUN/resource.jsonl" --out results/phase3e/processed --figures
```

配对汇总以seed为簇列举3^3个bootstrap重采样，报告off-minus-on差的95%区间；三个种子只作校准，不能推出尾部总体规律，不报告P99。TTFT从预定offered时间至首Token，包含Host提交迟延；生成期记录每Token可见时间。未完成run或缺少offered结果硬失败，保留失败raw。GPU每秒采样中其他进程会影响资格；不是设备全局锁或硬隔离。
