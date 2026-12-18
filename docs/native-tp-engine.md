# 原生持久化分布式引擎

`DistributedEngine` 负责一个副本内的调度与进程管理，每张 GPU 启动一个 `ember.distributed.worker`。TP、EP 共用这条路径，多副本由 `DataParallelEngine` 管理。参数与归档兼容性见[接口契约](team/interfaces.md)，各模型的验证结果见[核心实验](experiments/README.md)。

## 执行与所有权

coordinator 持有 tokenizer、请求队列、Scheduler、prefix 索引和逻辑页分配；通过私有有序 Pipe 向各 rank 提交同一个执行计划，每次一个 RPC 在途。worker 持有本 rank 权重分片、固定物理 KV、静态图输入、图、当前通信资源和执行 stream。仅 rank0 采样；全 rank 比对属于诊断，不放入每步服务热路径。

模型结构和权重分片由 ModelAdapter 管理；Decode/PrefillExecutionPlan 管理输入、attention 与 forward；GraphManager 管理 capture/SAVE/LOAD/replay。后端声明 InitContract，BoundInitPlan 绑定当前进程回调与 owner。接口细节见[契约](team/interfaces.md)。

```text
declared → resources_ready → communication_ready → graphs_ready
                                                      ↓ 全组提交
                                                    ready → drained → closed
```

native、SAVE、LOAD 是并列分支。LOAD 禁止 Python CUDA Graph capture，无静默 capture/eager 回退。当前 communicator、peer 表、buffer 在本进程重建，不复用旧 IPC handle。所有 collective 使用 owned stream；图销毁先于通信资源释放。

## 统一恢复与归档

Qwen3 TP4 BF16、FlashInfer、`decode_fastpath + decode_fusion` 的 SAVE/LOAD 自动使用 InitPlan、CPU 权重双缓冲、提前 module/exec 预热与逐图交接。权重值填充与地址准备分离，但未完成权重/运行状态/prefill/全 rank 就绪前不能执行或 Ready。其他后端沿用通用 warmup；TinyLlama 尚未取得免 forward InitPlan 资格。

每 rank 仍保存和恢复完整节点归档，不采用跨 rank 单模板恢复。SAVE 根目录必须不存在，各 rank 写 `rank_N/`，全部完成后原子发布 `complete.json`。当前格式 `ember-tp-v2`，执行布局 `batched-prefill-v1`，模型执行 `dense-decoder-v2-fp32-llama-residual`；具有 InitPlan 的后端协议为 `backend-init-plan-v3-batch-prefill`。改变实现/ABI/布局需新 SAVE，不回填旧身份。

coordinator 检查配置及 rank 完整集合，各 rank 核实际 Runtime/Torch/CUDA/GPU 身份和资源地址。完整 checkpoint 内容 SHA 与实验来源在服务外记录，启动不扫描全部权重。合格 Runtime 文件指纹及重建入口见[Runtime 文档](../runtime/native_restore/README.md)。已删除的恢复实验开关仅见[历史归档](experiments/native-engine-history.md)。

## 调度与模型边界

固定物理 KV storage 上按需分配逻辑页；prefix cache 只发布完成的 KV，COW 源页保活至全部 rank 复制完成。内存压力下先逐出缓存，再回收未入选请求重算。prefix 元数据不跨进程持久化，LOAD 后从空请求缓存开始。

每迭代 decode 优先，多请求 prefill 共享 token 预算并展平为单次模型 forward；不是同一 forward 的 prefill/decode 混合执行，也没有跨迭代 CPU/GPU overlap。prefill workspace 在 decode 图地址固定后创建，prefill 仍 eager，decode 选择固定 bucket/padding 后 replay。

TP 默认使用 packed QKV/gate-up 和融合小算子。显式 `--decode-fastpath` 选择词表分片、残差执行与通信/input 优化；Qwen3 可再启用 `--decode-fusion`，要求 BF16、context≤256，使用融合 QK/RoPE/KV、短上下文 attention 和小消息 push。该 push 复用固定 SGLang kernel/JIT 基础包，不依赖其引擎。`--borrow-reduce-output` 是 TP4 fastpath 通信输出生命周期选项，不是恢复策略；开关/配置均进入归档身份。

Llama 不使用 Q/K Norm，支持 default/llama3 静态 RoPE 和多 EOS；禁止 Qwen3 专用 decode_fusion。Llama TP fastpath 静态使用 FP32 残差，其他权重/GEMM/KV/通信保留 BF16。TinyLlama 的 GPU 精度/SAVE/LOAD 已验收，llama3 scaled RoPE 仅 CPU 验证。跨 batch/冷热点的近分数 greedy 可分叉，同配置 SAVE/LOAD 必须逐位一致。

## 使用

先取得 GPU scheduler 有效分配，再设置 `CUDA_VISIBLE_DEVICES` 为分配设备。合格环境为 Linux、H20、Torch `2.14.1+cu130` / CUDA `13.0`、FlashInfer `0.7.4` 与报告指纹对应 Foundry；基础依赖下限不是全部版本的运行保证。

```bash
python -m ember.cli --model /path/to/Qwen3 --tp-size 4 \
  --mode save --archive /path/to/new-archive --attention flashinfer \
  --max-batch 16 --max-context 64 --num-blocks 40 \
  --decode-fastpath --decode-fusion --prefill-chunk-size 128 \
  --worker-log-dir /path/to/save-logs --prompt 'The capital of France is'

# SAVE 退出后在新进程 LOAD，保持模型、容量、执行与 Runtime 身份相同。
python -m ember.cli --model /path/to/Qwen3 --tp-size 4 \
  --mode load --archive /path/to/new-archive --attention flashinfer \
  --max-batch 16 --max-context 64 --num-blocks 40 \
  --decode-fastpath --decode-fusion --prefill-chunk-size 128 \
  --worker-log-dir /path/to/load-logs --host 127.0.0.1 --port 8000
```

TinyLlama 使用相同接口，模型路径换为对应 checkpoint，并去掉 `--decode-fusion`。命令是使用示例，非所有历史实验的复现配置；复现时以具体报告为准。

不传 `--prompt` 提供 `/generate`、`/generate_stream`、`/health`、`/stats`、`/profile`；详细计时需 `--profile`。Python API 支持 `submit_many`/`generate_many`，请求可连续加入。EOS 在入场时冻结；退出排空设备并释放本任务 worker，任一 rank 故障导致整组失败。

## 验证与计时

[单模型恢复检查](../experiments/native_tp_restore_check.py)、[多请求/前缀检查](../experiments/native_tp_prefix_benchmark.py)、[TinyLlama 验收](../experiments/native_tp_llama_acceptance.py)和[原始 SGLang 对照](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/stock_tinyllama_api_benchmark.py)保留为复现入口。CPU 测试位于 `tests/`，CPU 通过不代替 CUDA 模型验收。

GPU 测量在 h20 同机使用单调时钟，区分 API 构造、Popen→health、native graph_build、完整 materialize 和请求完成时间；重叠阶段不能相加，四 rank 耗时不能求和当启动收益。历史单轮最优不能归给新代码。当前状态、数值限制和暂停点统一见[状态文档](team/status.md)。
