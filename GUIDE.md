# Ember 启动与验证手册

**Qwen3-32B · BF16 · TP4 · h20**　终端 A 依次配置环境、SAVE、LOAD 并启动服务。终端 B 发送 HTTP 请求。已有本手册生成的归档时，可跳过 SAVE。

## 1. 配置 h20 环境

在终端 A 使用 Bash。示例使用已分配的 GPU 4–7 和对应的 CPU 90–179。换卡组时同步调整 `CUDA_VISIBLE_DEVICES` 和 `taskset`。

```bash
cd /home/kanascale/Ember
RUNS=$PWD/experiments/runs
PY=/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python
MODEL=$RUNS/p02-20261212/Qwen3-32B

export CUDA_VISIBLE_DEVICES=4,5,6,7
export PYTHONPATH=$PWD:$RUNS/restore-native-pipeline-20261204/runtime-v4
export LD_LIBRARY_PATH=/home/kanascale/envs/foundry-native-deps/lib
export EMBER_BLAS_WORKSPACE_LIBRARY=$RUNS/blas-workspace-20261206/native-v2/ember_blas_workspace.so
export EMBER_WEIGHT_TRANSFER_LIBRARY=$RUNS/native-bootstrap-20261215/libember_transfer-v2.so
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
```

Ember 会根据模型、硬件和并行配置选择启动优化。渐进式权重加载默认关闭。

## 2. 带时间戳 SAVE 与单次 LOAD

### SAVE 生成归档

每次 SAVE 都执行完整代码块。时间戳只在这里生成，记下输出的 `ARCHIVE` 路径。

```bash
ARCHIVE="$RUNS/qwen3-32b-tp4-$(date +%Y%m%d-%H%M%S-%N)"
printf 'ARCHIVE=%q\n' "$ARCHIVE"

taskset -c 90-179 "$PY" -m ember \
    --mode save --model "$MODEL" --archive "$ARCHIVE" \
    --tp-size 4 --max-context 4096 --max-batch 64 \
    --device-memory-budget-mib 24576 \
    --prompt 'The capital of France is' --max-new-tokens 16 &&
test -s "$ARCHIVE/complete.json" && echo "SAVE OK"
```

确认输出包含 `SAVE OK`，并检查启动日志中的 `image=True` 和 `shared_blas=True`。

### LOAD 验证单次推理

在同一终端直接复用 `$ARCHIVE`。重新登录后，先执行第 1 节，再粘贴 SAVE 输出的 `ARCHIVE=...` 赋值行。

```bash
taskset -c 90-179 "$PY" -m ember \
    --mode load --archive "$ARCHIVE" \
    --load-device-memory-budget-mib 32008 \
    --prompt 'The capital of France is' --max-new-tokens 16
```

核对两次输出的 `token_ids` 非空且逐项相同。LOAD 会从归档继承模型路径、TP 并行度和图布局。

## 3. LOAD 启动 HTTP 服务并调用 API

### 终端 A · 启动服务

```bash
taskset -c 90-179 "$PY" -m ember \
    --mode load --archive "$ARCHIVE" \
    --load-device-memory-budget-mib 32008 \
    --host 127.0.0.1 --port 8000
```

看到 `Ember ready` 后保持终端运行。按 `Ctrl+C` 停止服务。

### 终端 B · 检查服务

在 h20 新开终端。确认 `/health` 返回 `{"status":"ready"}`，`/v1/models` 列出 `Qwen3-32B`。

```bash
URL=http://127.0.0.1:8000
curl -fsS "$URL/health"
curl -fsS "$URL/v1/models"
```

### 终端 B · 发送请求

```bash
# 原生生成，返回 text 和 token_ids
curl -fsS "$URL/generate" -H 'Content-Type: application/json' \
    -d '{"prompt":"The capital of France is","max_new_tokens":16}'

# OpenAI 兼容文本补全
curl -fsS "$URL/v1/completions" -H 'Content-Type: application/json' \
    -d '{"model":"Qwen3-32B","prompt":"The capital of France is","max_tokens":16}'

# OpenAI 兼容对话
curl -fsS "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"Qwen3-32B","messages":[{"role":"user","content":"请简单介绍一下大语言模型。"}],"max_tokens":512}'

# 流式对话，逐段输出，最后收到 data: [DONE]
curl -fsSN "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"Qwen3-32B","messages":[{"role":"user","content":"请介绍 CUDA Graph。"}],"max_tokens":512,"stream":true}'
```

### 终端 B · 检查恢复与监控指标

```bash
curl -fsS "$URL/stats" | python3 -m json.tool
curl -fsS "$URL/metrics"
```

检查 `plan_source` 为 `archive`、`world_size` 为 `4`，且 `rank_startup` 中四个 rank 的 `cuda_capture_calls` 均为 `0`。

## 4. 切换并行方式与优化

按下表调整第 2 节的 SAVE 参数，并同步设置 `CUDA_VISIBLE_DEVICES`。运行时选项可在 LOAD 时传入。总卡数为 DP × TP，指定 EP 时为 DP × EP。TP、EP 可取 1、2、4，EP 须为 TP 的整数倍。用 `/stats` 核对各项配置。

| 功能 | 启动参数或操作 | 验证 |
|---|---|---|
| 张量并行 | 四卡改用 `--tp-size 4 --decode-fastpath` | `world_size=4`，`layout` 与分片一致 |
| 专家并行 | Qwen3 MoE 用 `--tp-size 1 --ep-size 4`，关闭 fastpath | 检查 `experts` 和 `layout` |
| 数据并行 | `--tp-size 2 --dp-size 2`，可加 `--cache-aware-routing`。共用一份 TP2 归档时 LOAD 加 `--shared-replica-archive` | `dp_size=2`，`replicas` 中两组均 ready，查看 `routing` |
| [分离部署与弹性副本](docs/team/interfaces.md#本机-kv-与多副本服务) | 单副本归档 LOAD 加 `--dp-size 2`，二选一 `--split-serving` 或 `--elastic-replicas` | 检查 `split` 或 `membership` |
| 统一资源与权重布局 | 在 TP4 fastpath 上加 `--operator-resources --weight-packing` 后重新 SAVE | 检查各 rank 的 `resource_memory` 和 LOAD 的 `stages.weight_views_end_monotonic` |
| 权重加载重叠 | TP4 fastpath 的 SAVE 和 LOAD 加 `--overlap-weight-loading` | 核对 `rank_startup[].stages.weight_pipeline` 和 `stages.optimizations` |
| 弹性 KV | 安装 `python -m pip install -e '.[elastic-kv]'`，TP4 fastpath 加 `--elastic-kv --device-memory-budget-mib 24576`，按每卡预算调整 | `memory_budget.kv_group_limit`，压力下观察 `kv_preemptions` |
| Prefill 图与流水 | 启用算子资源后，SAVE 和 LOAD 加 `--prefill-decode-overlap --worker-prepare-overlap --prefill-graphs` | 发 160 token 的输入，核对 `chunk_prefill_steps` 和 `stages.prefill_plan_source` |
| 前缀复用 | 连续两次提交完全相同、超过 16 token 的提示 | 第二次 `prefix_hit_tokens` 增长 |
| 限流与超时 | 启动加 `--max-inflight-requests 4`，请求可传 `priority`、`timeout_ms` | 超额返回 HTTP 429，超时返回 504 |

## 5. 其他任务与模型能力

**向量与重排**　在 Python ≥ 3.11 环境运行 `python -m pip install -e .` 后，在终端 A 按需启动一个 CPU 服务。终端 B 执行对应的 `curl`。切换任务前先停止原服务。

```bash
M=/path/to/models
python -m ember --task embed --model "$M/Qwen3-Embedding-0.6B" --task-device cpu --mode eager --port 8001
# 或
python -m ember --task rerank --model "$M/Qwen3-Reranker-0.6B" --task-device cpu --mode eager --port 8002
```

```bash
curl -fsS http://127.0.0.1:8001/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input":["Paris","London"]}'
curl -fsS http://127.0.0.1:8002/v1/rerank -H 'Content-Type: application/json' \
  -d '{"query":"What is the capital of France?","documents":["London is the capital of the United Kingdom.","Paris is the capital of France."],"top_n":2,"return_documents":true}'
```

向量应返回两个 1024 维的 `data[].embedding`。重排应返回 `results[0].index=1`，巴黎句子的 `relevance_score` 更高。

**扩展能力**　按需安装 `python -m pip install -e '.[structured,vision]'`。点击功能名查看完整参数与适用模型。

| 功能 | 如何启动 | 如何验证 |
|---|---|---|
| [采样与约束](docs/team/interfaces.md#文本采样与约束) | `/generate` 请求加入 `"sampling":{"regex":"[0-9]{3}"}` | `text` 为三位数字 |
| [投机解码](docs/team/interfaces.md#投机解码) | `/generate` 请求加入 `"sampling":{"speculative_tokens":3}` | 查看 `speculation`，对照普通贪心生成的 `token_ids` |
| [Qwen3.5 混合模型](docs/team/interfaces.md#混合文本生成向量与重排) | `python -m ember --task hybrid --model "$M/Qwen3.5-0.8B" --mode native --max-context 128 --block-size 4 --num-blocks 129 --prefill-chunk-size 16 --prompt Hello` | 检查续写，带 MTP 权重时加 `--mtp` 并对照普通贪心输出 |
| [图文生成](docs/team/interfaces.md#图文输入) | LLaVA-1.5 用 `--tp-size 4 --max-context 2048 --num-blocks 1025 --image "$PNG" --prompt 'USER: <image> What color is it? ASSISTANT:'` | 换两张不同颜色的图片核对回答 |
| [LoRA](docs/team/interfaces.md#离线准备) | `python -m ember.weights.lora --model "$MODEL" --adapter "$PEFT_DIR" --output "$NEW_LORA_DIR"`，服务加 `--lora-adapter "a=$NEW_LORA_DIR"` | `lora_adapters` 包含 `a`，用 `/generate` 传 `"adapter":"a"` 验证 |
| [权重量化](docs/team/interfaces.md#量化部署) | `python -m ember.weights.quantize --model "$MODEL" --output "$NEW_MODEL" --format int4 --group-size 128`，用新目录启动 | 核对 `quantization`，新建归档再对比 SAVE 与 LOAD |

## 6. 验证吐词正确性

- **同一引擎**　按第 2 节检查 SAVE 与 LOAD 的完整 token ID，再用相同提示分别单独请求和并发请求，按请求核对输出。
- **跨框架**　固定权重、输入 ID、贪心解码和 EOS 规则。先检查有标准答案的短题，开放生成记录首次分叉位置。
- **离线复核**　在 h20 的 Ember 仓库根目录运行 `python3 experiments/runs/token-check-20261221/compare.py`，无需 GPU。`failed` 是未满足预设答案的请求编号，`divergences` 是框架之间输出不同的请求。

[三框架实测与样例](docs/experiments/2026-12-21-token-correctness.md) · 92 条受控请求中，Ember 与 vLLM 逐 token 一致 92 条，与 SGLang 一致 91 条。三者各答对 87 条，均按内容和格式严格判定。

## 7. 验证性能

- **启动**　复现约 5 秒结果时，先核对[启动复现清单](docs/experiments/startup-checklist.md)。同机从创建新进程前计时，分别记录引擎 Ready、首 token 和首条完成。HTTP 服务另测到 `/health` 首次就绪，`startup_seconds` 是引擎内部计时。SAVE 和缓存准备成本单列，优化前后统一比较 LOAD。
- **服务**　按[压测指南](benchmarks/README.md)固定模型、硬件、并行度、显存预算、负载、预热与稳态窗口。检查输出、有效并发、输出 token/s、首 token 延迟、每 token 延迟、抢占和请求期显存。
- **工具自检**　`python -m unittest discover -s benchmarks/tests -p 'test_*.py'` 应显示 `OK`。模型实测范围见[实验索引](docs/experiments/README.md)。

以上示例用于功能验证。更改模型、分片方式、图布局或 Foundry 构建后请重新 SAVE。若恢复失败，先核对[运行时依赖](runtime/native_restore/README.md)和[参数兼容条件](docs/team/interfaces.md)。
