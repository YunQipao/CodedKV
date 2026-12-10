# 生产基线

AsymCache 论文指定 vLLM commit eb1f068d5fd78fb68a861a751caa5d9dc3e71904 已从现有源码归档传到独立研究环境。在使用系统包只读复用的项目虚拟环境中尝试 editable build。首次 metadata 失败缺少 setuptools_scm，保留日志后获取固定依赖并再试。后续构建结果见运行记录。完整 MSA/POD 编译、连续 batching、Paged Decode 与 Replay 的统一生命周期仍未完成。Python 3.12 本身在该提交支持范围内，不能把它当必须停止的原因。

Holemiss #70627 仍为 draft 并依赖其它 PR。已复核其 TP1/PP1 混批与 B300 路径。尚无 A100 官方端到端数据。基础 FA2 页式路径属于成熟 kernel 的项目适配。

本阶段没有继续对旧 HF 串行混跑搜索阈值，也没有宣称生产 TTFT/Goodput 获得新提升。正式系统收益仍受生产基线缺口约束。 [AsymCache](https://github.com/PKU-DAIR/AsymCache-Artifact) · [Holemiss](https://github.com/vllm-project/vllm/pull/70627)


本轮实际修复链：项目venv只读继承系统包；独立安装setuptools79.0.1、setuptools-scm8.3.1、packaging25.0；源码归档没有.git，显式设置SETUPTOOLS_SCM_PRETEND_VERSION=0.9.0仅供打包，不能当原引擎release。CMake首次因服务器DNS不可用无法获取CUTLASS；本机下载v3.9.2经SHA一致中转后，下一次停在FlashMLA下载。再中转CMake锁定的FlashMLA与vLLM FlashAttention提交，设置官方本地源码环境变量，实际进入sm80编译。

6分钟、2个CPU构建job的首次完整编译窗口超时124，无编译成功结论；另启8个job的有限续试。系统有128逻辑CPU、约472GB可用RAM，未修改全局依赖和GPU模式。当前torch为NVIDIA2.7开发wheel，尚非官方artifact完整匹配环境。原始日志保留metadata失败、网络失败与超时，后续结果另记。
