# S1 graph 63 capture-free static prep / Reviewer 结果

- 状态：独立审查与修复复核完成；**建议接受固定 fork 的 opt-in CPU 切片**，仅限静态资源准备接缝，不代表可执行图。
- 结论：默认构造仍调用完整 `capture()`；显式 `prepare_graph63_static_only=True` 在静态 buffers、registry 与 FlashInfer graph state 初始化后跳过构造尾部 capture，未捕获实例的普通 `can_run_graph`/`execute` 被拒绝。正常调用方没有传该 opt-in，因此当前服务器启动不会自动走新路径。
- 改动：仅本报告；未改固定 fork、测试、其他专家报告或 canonical 文档。
- 验证：`python -m unittest tests.test_graph63_capture_free_prep tests.test_graph63_framework_resources tests.test_current_tensor_resources -q` 17 项通过；嵌套 fork `git diff --check` 通过。原审查的缺资源/缺 graph state 反例修复后均拒绝。测试是 AST 提取 helper 的隔离执行，未运行完整 SGLang 构造、CUDA、模型或 SSH。
- 证据：嵌套 fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 对 `decode_cuda_graph_runner.py` 的实际 `git diff`；`tests/test_graph63_capture_free_prep.py`；固定 launcher `experiments/run_sglang_foundry_tp2.py`、`base_runner.py`、`flashinfer_backend.py`、`runner_backend/utils.py` 与 `full_cuda_graph_backend.py`。
- 契约影响：接口必须区分 `graph63_static_prepared`、attention plan/通信 Ready、`graph63_capture_complete` 与可 replay；`graph63_static_owners` 是对象身份快照，不是排他 pin/epoch。下一任务须建立独立调用方和真实 owner pin，不能把 opt-in 实例发布为普通 decode graph runner。
- 计划复评：允许进入预约后的限定 GPU smoke，先证实 constructor 前半段在实际固定环境可达、无完整 model forward/capture、资源身份与 FlashInfer plan 可单独准备；随后才考虑全模型图绑定。若 plan/通信/activation 仍只能靠完整 capture 产生，应停此接缝并改方案。
- 独立核验：Reviewer 核对默认/opt-in 分支、固定 launcher 的 1..64 buckets、disable-padding/full backend/TP4 配置，以及 FlashInfer graph state 构造和 backend constructor。替代解释是 CPU fake 的静态字段符合合同而真实 GPU 初始化或独立 plan 仍失败。
- 资源清理：未使用 GPU、预约、SSH 或后台进程；不适用。

## 审查范围与修复复核

固定 fork 的 `DecodeCudaGraphRunner.__init__` 在 opt-in 资格检查后仍沿原路径执行 `attn_backend.init_cuda_graph_state(max_bs,max_num_token)`、`DecodeInputBuffers.create()`、`build_decode_registry()` 等；尾部改为 `_finish_graph63_static_prep(flag)`。默认 `False` 走原 `with model_capture_mode(): self.capture()`，并在成功后设置 `graph63_capture_complete=True`。显式 opt-in 仅在 `graph63_static_prepared=True` 返回；`can_run_graph` 返回 False，`execute` 在 backend replay 之前抛 `RuntimeError`。本轮没有修改 `model_runner_components/cuda_graph_setup.py` 等调用方，实际服务仍使用默认完整 capture。

### 初审发现 1：不完整 owner 与空 FlashInfer state 被标 prepared（已修复）

旧 finalizer 只检查 buffers/registry/backend/output owner 与 bucket；用隔离测试 fixture 把 `model_runner.model`、`token_to_kv_pool` 或 `req_to_token_pool` 设为 None，或让空 backend 缺 `cuda_graph_kv_indices`，都曾得到 `graph63_static_prepared=True`。现在 finalizer 明确拒绝这些缺项，并调用 `_validate_graph63_flashinfer_graph_state` 检查 workspace、`kv_indptr`、`kv_last_page_len`、indices、metadata 字典的类型、数量、dtype/device 与按 max bucket/context 的最小容量。原反例现在均报 `ValueError`；新增负例覆盖缺 owner、缺/短 indices 与其他静态字段。这是 graph state 的宿主可见检查，**不证明 wrapper 已 plan**。

### 初审发现 2：graph 63 资格 gate 允许配置漂移（已修复）

固定 launcher 传 `--tp-size 4`、`--cuda-graph-backend-decode full`、`--disable-cuda-graph-padding`、`--cuda-graph-bs-decode 1..max_batch`，在 `tp4-boundary` 至少 64 buckets。runner 的 `disable_padding` 会改变 graph key/attention variant 与 `backend.can_run` 分支；TP4 标签本身也不排除 DP/attention-CP、LoRA、量化或 overlap。旧 gate 只检查 TP4/PP1/model shape/dtype/backend 类型，可能把不同结构条件误标为 graph 63。现在明确要求无 LoRA/量化/torch.compile/spec、DP/attention-DP/attention-CP/DCP 均 1、disable-padding=True、two-batch-overlap=False、decode backend=`full`，并保留 batch 1 包含于原 buckets 的检查。隔离 CPU 负例逐项覆盖这些差异。其他环境/构建身份仍须 GPU smoke 记录，不能仅由 gate 推断 oracle 等价。

## 事实与剩余门槛

- `BaseRunner.__init__` 只建 runner 引用/设备与插件；固定 `FullCudaGraphBackend.__init__` 初始化图容器/租约，没有在 constructor 内执行 `capture_one`。`MetadataGlueGraph.__init__` 仅建状态，实际小图 capture 在后续 `run`；FlashInfer `init_cuda_graph_state` 分配/初始化 index tensors，不执行初始 `plan()`。源码检查没有发现 opt-in 前半段的完整模型 forward/capture 调用。但隔离 AST 测试没有执行真实 constructor，故 GPU 前不能把此读码结论升级为运行证据。
- 原 `BaseRunner._warmup()` 在完整 `capture()` 中先调用，会准备通信和模型 capture 资源；opt-in 跳过整个 tail capture，也跳过 warmup。当前 `graph63_static_prepared` 只代表静态 decode/attention graph state 分配，不代表 symmetric workspace finalized、push group Ready、FlashInfer `_cached_module`/plan、generator/VMM/activation 或 1,095 节点当前 ABI。
- `graph63_static_owners` 保存 model/KV/request/buffers/registry/backend/output 的引用供身份比对，没有阻止这些对象内部 tensor 或 plan 被换代。需要真实 pin/epoch 覆盖 model replacement、KV resize、decode recapture、attention plan 重建及 output 借用内存的 Python 使用期；还需在实例被服务调用方持有时防止任何直接 backend replay。
- 固定 fork 的当前 opt-in 仅可在新独立实验入口调用；真实服务正常启动仍完整 capture。GPU smoke 必须以服务器同机记录版本/配置、完整 capture/forward 次数、资源/plan 身份、受控输出与停止条件，并在 gpu-scheduler 成功预约后进行。CPU 4 项隔离测试和 diff check 不是模型正确性或性能收益证据。
