# Ember 原型

单会话接手入口：[项目与架构](docs/team/project.md) · [当前状态](docs/team/status.md) · [工作约定](AGENTS.md)。原有策略与实验文档保留；接手时先核对实际工作区、版本和暂停点。

最新跨 rank 实现已在固定 Qwen3-32B BF16 TP4 配置下完成全部 64 图的当前参数独立构建与模型输出验收。Framework 提供当前资源、函数和通信参数，Runtime 批量绑定并持有 native 图；非代表 rank 不做完整模型 capture，也不读取自己的完整节点归档。同口径启动优化约 14.4%；50ms 精测仍比 capture 慢 0.27–0.54s，稳态吞吐基本持平。详见[批量绑定实验](docs/experiments/2026-12-02-batch-current-binding.md)及[复现与证据说明](experiments/results/README.md)。

项目维护的公开研究工作台：[Ember Research Lab](https://ember-lab.pastel-hill-2334.chatgpt.site)。站点源码位于 [`site/ember-lab`](site/ember-lab/README.md)，实验与策略仍以本仓库文档为准。

当前研究已在成熟框架集成中完成 [SGLang TP2 push](docs/experiments/2026-11-29-h20-sglang-custom-push.md) 和 [TP4 表项 pull](docs/experiments/2026-11-29-h20-sglang-tp4-pull.md) 的独立 LOAD、受控输出及性能验证。固定 H20/Qwen3-32B BF16 下，TP4 恢复 LOAD 相对 Symm 吞吐 +2.6%–12.8%，热缓存进程重启至首请求完成约快 1.25×；适用范围、残余差额和原始数据见实验记录。这些能力位于实验集成层，下面的 Ember 命令仍是单卡原型。近期安排见[当前执行计划](docs/strategy/ember-prototype-execution-plan.md)，资源边界见[通信恢复契约](docs/experiments/sglang-communication-resource-contract.md)。

Ember 是面向 CUDA Graph 跨进程持久化的单 GPU 推理原型。当前代码实现了 Qwen3 Dense 的最小推理路径：本地 safetensors 加载、逐 token 或整段 prompt prefill、贪心 decode、分页 KV cache、基础 continuous batching，以及固定 batch 的 Decode Graph 管理。Graph 后端有 eager、原生 CUDA Graph、Foundry SAVE 和 Foundry LOAD 四种模式。

设计依据见 [Co-design 路线图](docs/strategy/ember-co-design-roadmap.md)。这是 **V0/V1 的第一条纵向路径**。Qwen3-1.7B 的单卡生成、跨进程 Graph 恢复与 HTTP Serving 已在 [h20 首次实验](docs/experiments/2026-11-27-h20-smoke.md)中通过；FlashInfer decode 的验证见 [实验记录](docs/experiments/history.md#2026-11-27-h20-flashinfer)。[逐 token Graph prefill](docs/experiments/history.md#2026-11-27-h20-prefill-profile)和[整段 prompt prefill](docs/experiments/history.md#2026-11-27-h20-full-prefill)均已有探索性测量，稳健基线仍需重复实验。

## 运行条件

- Linux、NVIDIA GPU、可用的 CUDA 驱动；进程只能看到一张 GPU。
- 本地 Qwen3 **Dense** 模型目录，包含 `config.json`、tokenizer 文件和 `*.safetensors`。
- 匹配的 PyTorch / CUDA 环境。SAVE / LOAD 还需要与该 PyTorch 版本配套的 Foundry wheel。
- 使用 `--attention flashinfer` 或 `--chunk-attention flashinfer` 时需要与 GPU/CUDA 环境匹配的 FlashInfer；历史 h20 验证为 0.6.13，[新版 full-prefill / decode 验收](docs/experiments/history.md#2026-11-29-h20-foundry-graph-switch)为 0.7.4。

```bash
python -m pip install -e .
# 需要持久化时，在与 PyTorch 匹配的 Foundry wheel index 安装：
python -m pip install -e '.[foundry]'
```

具体 wheel 配对和安装源以 [Foundry 安装说明](https://github.com/foundry-org/foundry#installation) 为准。Foundry 的 CUDA hook 由 `ember` 命令在 CUDA 初始化前通过 `LD_PRELOAD` 重新启动自身。

## 一次生成

```bash
ember --model /path/to/Qwen3-0.6B --mode eager --prompt '你好' --max-new-tokens 16
ember --model /path/to/Qwen3-0.6B --mode native --prompt '你好' --max-new-tokens 16
ember --model /path/to/Qwen3-0.6B --mode native --attention flashinfer --prompt '你好' --max-new-tokens 16
```

SAVE 与 LOAD 必须使用相同模型、GPU、PyTorch/CUDA 和所有容量参数。SAVE 的 archive 路径须不存在，LOAD 使用同一目录。每个命令都是独立进程：

当前归档格式 2 还记录 Foundry 实际构建文件的指纹；版本名称相同但文件不同会提前拒绝 LOAD。格式 1 请保留原环境复现，或使用新目录重新 SAVE，不能给旧归档回填当前指纹。具体范围见[运行库身份与迁移说明](docs/experiments/2026-11-29-h20-archive-runtime-identity.md)。

```bash
ember --model /path/to/Qwen3-0.6B --mode save \
  --archive /path/to/ember-archive --prompt '你好' --max-new-tokens 16

ember --model /path/to/Qwen3-0.6B --mode load \
  --archive /path/to/ember-archive --prompt '你好' --max-new-tokens 16
```

默认 Graph batch bucket 为 1、2、4，最大上下文 256 token，KV block 大小 16、block 数量 128。可以通过 `--max-batch`、`--max-context`、`--block-size`、`--num-blocks`、`--region-size` 和 `--base-addr` 调整。Foundry 的虚拟地址区默认 16 GB；模型和 Graph 需要更多空间时须调大。Graph 默认只在整个 batch 都进入 decode 阶段时 replay；prefill 和混合 batch 走 PyTorch attention 的 eager 路径。因此默认配置下 `max_new_tokens=1` 不会使用 decode graph。`--attention flashinfer` 使 decode 调用 FlashInfer paged KV attention，默认 `torch` 保留为对照。再加 `--graph-prefill` 可让逐 token prefill 和混合阶段复用同一 FlashInfer Graph。实验开关 `--full-prefill` 使用 PyTorch SDPA 为每个新请求一次计算整段 prompt，将 KV 写入已有分页 slot，再进入 decode；每个请求的 prefill 仍依次执行。`--prefill-chunk-size 16` 则每轮最多处理单个请求的 16 个 prompt token，在 chunk 间轮转请求并执行已有 decode；三个 prefill 开关互斥。可选 `--chunk-attention flashinfer` 让 chunk attention 直接读取分页 KV，默认仍为 PyTorch；[初步 GPU 验证](docs/experiments/2026-11-28-h20-paged-prefill.md)已通过输出检查，但未显示稳定的端到端收益。

## HTTP 服务

不传 `--prompt` 时启动服务。`--mode load` 会在服务就绪前恢复 Graph，且不重新 capture。

```bash
ember --model /path/to/Qwen3-0.6B --mode load --archive /path/to/ember-archive \
  --host 127.0.0.1 --port 8000

curl -s http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"你好","max_new_tokens":16}'

curl -N -s http://127.0.0.1:8000/generate_stream \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"你好","max_new_tokens":16}'
```

`/generate_stream` 使用 SSE，每次发送累计的 `output_ids`，结束时发送 `[DONE]`；用于与上游服务在同一客户端边界测量 TTFT。[GPU 验收](docs/experiments/history.md#2026-11-28-h20-ember-http-streaming)已覆盖 eager、原生 Graph、Foundry LOAD 的完整输出和 Graph replay。`GET /health` 返回就绪状态，`GET /stats` 返回实际 batch 和 Graph replay 计数。多个 HTTP 请求会进入同一个 GPU worker，在 token 边界加入 batch；[h20 并发实验](docs/experiments/history.md#2026-11-27-h20-batch)已观察到四路请求形成 batch 4。当前调度器一次为请求预留全部 KV 容量，队首请求等不到 block 时后续请求也等待；这些是原型的简单策略。

## 资源生命周期

| 阶段 | Ember 资源与行为 |
| --- | --- |
| Prepare | LOAD 校验归档与 Foundry 构建身份，再导入 kernel binary；读取模型配置和 tokenizer。 |
| Materialize | Foundry 预留虚拟地址区；按同一顺序创建模型权重、KV cache 和固定 Graph 输入缓冲区。FlashInfer 模式还为每个 batch bucket 创建 wrapper、128 MiB float workspace、内部 int workspace 和 page metadata 缓冲区。 |
| Capture / Restore | SAVE/LOAD 均在 capture/restore 前对固定 bucket 调用 FlashInfer `plan()` 并 warmup。SAVE 捕获 Graph；LOAD 校验配置和静态 GPU 地址，恢复 Graph，不重新 capture。 |
| Plan / Execute | Scheduler 分配 block；每个使用 FlashInfer 的 step 在 Graph 外重新 `plan()` 并同步复制 page metadata 到固定 GPU 缓冲区；随后 Graph replay 或 eager forward。 |

Graph 直接引用的权重、KV cache、静态输入、FlashInfer GPU workspace/metadata 以及 Graph 输出都由进程长期持有。Request、token 列表和调度元数据是动态资源，不写入 archive。Archive 中 `ember.json` 记录了配置、容量、GPU 环境、固定输入与 KV 地址；FlashInfer 模式还记录 workspace/metadata 地址，LOAD 在执行前校验。模型权重和 FlashInfer Python wrapper 在新进程重新创建。

可选 paged chunk prefill 在 Graph materialize 后另建一个 FlashInfer workspace；它只用于 eager 的 chunk forward，不被 decode Graph 捕获。每个 chunk 的页表和 plan 在运行时重建，并在同一模型的各层复用。

## 当前限制与验证

- 默认 prefill 仍逐 token 使用 PyTorch 固定最大上下文 attention；启用 `--graph-prefill` 后逐 token 使用 FlashInfer Graph。可选 `--full-prefill` 已实现单请求多 token forward，`--prefill-chunk-size` 已实现可轮转的多 token chunk；原有 chunk 路径已通过 h20 的 batch、SAVE/LOAD 和 LOAD→HTTP 长 prompt 验证，详见[实验记录](docs/experiments/history.md#2026-11-27-h20-chunk-prefill)。新 paged chunk attention 已通过 batch、SAVE/LOAD 和 LOAD→HTTP 的输出验收。跨请求批量 prefill 尚未实现。`plan()` 每步在 CPU 侧重算；[分段测量](docs/experiments/2026-11-28-h20-paged-prefill.md)显示页表与张量构造仅占少量时间，应先研究整模型 forward 的次数。
- 仅支持 Qwen3 Dense、未缩放 RoPE、单 GPU、贪心采样；没有 TP/EP、MoE、prefix cache 或 speculative decoding。
- h20 上 Qwen3-1.7B BF16 的 eager、native、Foundry SAVE/LOAD 和 LOAD 后 HTTP 生成已与 Hugging Face 短 prompt 的贪心 token 对齐；详见[实验记录](docs/experiments/2026-11-27-h20-smoke.md)。本地机器仍缺少 PyTorch/Foundry/CUDA，不能运行 GPU 验收。
- `python3 -m unittest discover -s tests -v` 检查不依赖 GPU 的分页分配与调度行为。

当前已完成 chunk attention 成本定位、TP2/TP4 通信恢复及新版 Foundry 的 bucket 切换验证。继续项与停止条件统一维护在[近期执行计划](docs/strategy/ember-prototype-execution-plan.md)；已经由上游解决或没有原生收益的候选不再扩大实现。
