# Ember

[KV 交换、分离部署与副本管理](docs/team/interfaces.md#本机-kv-与多副本服务) · [P31–P35 实测](docs/experiments/2026-12-17-kv-service.md)

[弹性 KV 与在线缩扩容](docs/team/interfaces.md#弹性-mla-与物理-kv-上限) · [P29–P30 实测](docs/experiments/2026-12-17-elastic-mla.md)

[按模型能力继承启动优化](docs/team/interfaces.md#按能力继承启动优化) · [P26–P28 分阶段实测](docs/experiments/2026-12-17-portable-startup.md)

[MiniCPM3 推理与恢复](docs/team/interfaces.md#minicpm3-与分页-mla) · [P23–P25 分页 MLA 与 C64 实测](docs/experiments/2026-12-17-mla.md)

[W8A8、FP8 KV 和分层注意力](docs/team/interfaces.md#低精度执行与分层注意力) · [P20–P22 实测](docs/experiments/2026-12-17-precision-plan.md)

[分数图和批量投机接口](docs/team/interfaces.md#文本采样与约束) · [P17–P19 混合采样与 C64 结果](docs/experiments/2026-12-17-scored-decode.md)

[运行时加载和卸载 LoRA](docs/team/interfaces.md#按请求选择-lora) · [P16 全层 rank-16 验证](docs/experiments/2026-12-17-lora-scale.md)

[多 LoRA 解码图部署](docs/team/interfaces.md#按请求选择-lora) · [P15 混批图重放与纯文本对照](docs/experiments/2026-12-17-lora-graph.md)

[请求优先级、限额与多 LoRA](docs/team/interfaces.md#请求优先级与过载控制) · [P12–P14 GPU 采样和混批验证](docs/experiments/2026-12-17-service-extensions.md)

[请求取消、超时与断连](docs/team/interfaces.md#请求取消与超时) · [P10–P11 混批吞吐与 LOAD 对照](docs/experiments/2026-12-17-request-control.md)

[文本采样、约束、投机与 HTTP 服务](docs/team/interfaces.md#文本采样与约束) · [P5–P9 启动、吞吐与显存](docs/experiments/2026-12-17-service-stages.md)

Ember 通过 Framework + Runtime co-design，将 CUDA Graph Persistence & Restore 作为推理框架的原生能力，目标是恢复并拓展现有框架与 Foundry 集成时受兼容性限制的性能收益。

[当前状态](docs/team/status.md) · [项目架构](docs/team/project.md) · [源码导航](docs/team/project.md#源码导航) · [引擎使用](docs/native-tp-engine.md) · [核心实验数据](docs/experiments/README.md) · [工作约定](AGENTS.md)

## 当前实现

- TP 和 EP 共用 [DistributedEngine](ember/engine/coordinator.py) 与 [GPU worker](ember/distributed/worker.py)，DP 管理独立副本。支持 Qwen3 Dense、Qwen3 MoE 和 Llama。
- [量化部署](docs/team/interfaces.md#量化部署)、[图文输入](docs/team/interfaces.md#图文输入)和 [LoRA](docs/team/interfaces.md#功能依赖与-lora)已接入。[GPU 实测范围](docs/experiments/2026-12-16-quantization-vision.md)包含 INT4、受控视觉输入和 LoRA 切换。另见[整模型量化与预训练图文并发](docs/experiments/2026-12-17-precision-llava.md)。
- 模型适配、执行计划、图生命周期分离；后端声明初始化合同。native capture、Foundry SAVE、Foundry LOAD 是显式生命周期分支，LOAD 不回退 capture。
- 固定物理 KV storage 上的动态页管理、压力回收重算、prefix cache/COW、连续批处理与真正的 batched prefill。
- 合格 Qwen3 TP4 fused 后端自动使用 InitPlan、CPU 权重双缓冲、提前 module/exec 预热和逐图交接。Llama 等其他后端保留通用 warmup。
- 各 rank 持有完整归档并独立恢复，全部资源与权重就绪后发布全组 Ready。跨 rank 模板研究及进一步图恢复加速现已暂停。

实现不等于通用资格：真实模型验收集中在 H20、Qwen3-32B/TinyLlama-1.1B、BF16 TP4 短上下文。TinyLlama 的 Llama TP fastpath 使用 FP32 残差，权重/GEMM/KV/通信仍为 BF16；llama3 scaled RoPE 目前只有 CPU 证据。

## 运行入口

需要 Linux、已分配的 NVIDIA GPU、本地模型、匹配的 Torch/CUDA/FlashInfer；SAVE/LOAD 还需要合格 Foundry 构建。基础依赖下限不代表任意版本可运行 TP。环境、命令与归档兼容边界见[使用说明](docs/native-tp-engine.md)和[Runtime 说明](runtime/native_restore/README.md)。

```bash
python -m pip install -e .
# CUDA_VISIBLE_DEVICES 必须设为本次有效分配的设备。
ember --model /path/to/Qwen3 --tp-size 4 --mode native \
  --attention flashinfer --max-context 64 --prompt 'The capital of France is'
```

不传 `--prompt` 时提供 HTTP `/generate`、`/generate_stream`、`/health`、`/stats` 和 `/profile`；`--profile` 启用详细计时。未指定 TP 的单 GPU 原型仍保留，其能力不应与原生 TP 路径混用。

在服务器的另一个终端查看服务状态，无需激活推理环境。

```bash
URL=http://127.0.0.1:8000
curl -fsS "$URL/health"
curl -fsS "$URL/stats" | python3 -m json.tool
```

### 自动选择 SAVE / LOAD 优化

文本生成 CLI 默认在 SAVE 读取模型声明，通过 NVML 检查已分配的 H20 和组内 NVLink，再按本地注意力形状及后端指纹选择优化。LOAD 继承新归档的模型路径、并行度、图布局与调度参数。以下示例使用 BF16、TP4、C64。先配置匹配的 Foundry、FlashInfer、`nvidia-ml-py`、弹性 KV 依赖和原生库。

```bash
export EMBER_BLAS_WORKSPACE_LIBRARY=/path/to/ember_blas_workspace.so
export EMBER_WEIGHT_TRANSFER_LIBRARY=/path/to/libember_transfer-v2.so
archive=./archives/qwen3-32b-tp4
python -m ember --mode save --model /path/to/Qwen3-32B --tp-size 4 \
  --max-batch 64 --max-context 4096 --device-memory-budget-mib 24576 \
  --archive "$archive" --prompt 'The capital of France is' --max-new-tokens 16
python -m ember --mode load --archive "$archive" --load-device-memory-budget-mib 32008 --port 8000
```

- 在 SAVE 的输出中核对 `image=True` 和 `shared_blas=True`。LOAD 后查看 `/stats` 的 `rank_startup[].stages`，检查 `native_bootstrap`、`weight_restore` 和 `optimizations`。
- 单项消融可在 SAVE 加 `--no-prefill-graphs` 或 `--no-weight-packing`，并使用新目录。LOAD 可单独设置 `EMBER_NATIVE_LOAD=0`、`EMBER_TOKENIZER_OVERLAP=0` 或 `--no-mixed-forward`。显式参数优先，`--no-auto-startup` 切回手工配置。
- 未匹配已验收组合时保留原配置。旧归档仍需指定 `--model` 和未记录的运行参数。渐进式权重加载默认关闭。底层 Python `ParallelConfig` 保持显式配置。

## 核心结果与阅读顺序

最新 TinyLlama TP4 单轮对照：原始 SGLang + Foundry LOAD 的 Engine API 启动 15.804526s、输出吞吐 423.71 token/s；Ember 上一轮合格结果为 11.756603s、571.47 token/s。两组均为 25→32 token、并发 1，完整 32 token 相同；不是同期交错 A/B，API 启动不含外部模块导入，不是完整进程启动。详见[原始基线对照](docs/experiments/2026-12-05-stock-tinyllama.md)。

先读[当前状态](docs/team/status.md)，按[核心实验索引](docs/experiments/README.md)选择原始报告。失败、数值边界和无收益结果均保留；中间方案进入[阶段文档归档](docs/experiments/native-engine-history.md)，更早记录见[历史实验索引](docs/experiments/history.md)。本地原始证据与私有报告不随提交发布。
