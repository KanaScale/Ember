# S1 graph 63 current producer / 独立 Reviewer 结果

- 状态：完成两份 CPU 切片的独立审查与修复复核；**建议接受限定的 CPU 合同，保留 graph 63 接线门槛**。
- 结论：Framework 适配器只在调用方已提供模型/KV/decode/output owner 与真实 pin 时导出当前 tensor；Runtime producer 只从代表结构和显式当前 provider 构造受限 v2 sections。两处初审漏洞均已修复。真实无完整 capture 的准备点、push peer 参数、native 严格入口及模型输出仍不存在。
- 改动：只写本 `reviewer-report.md`；未修改被审代码、测试、固定 fork、服务器或 canonical 文档。
- 验证：本地 Windows CPU：`python -m unittest tests.test_graph63_framework_resources tests.test_current_tensor_resources -q` 13 项通过；`python -m unittest tests.test_current_v2_sections tests.test_representative_graph_source tests.test_foundry_binary_identity -q` 15 项通过；两段初审负例修复前接受、修复后拒绝。无 SSH/GPU/模型。
- 证据：`ember/graph63_framework_resources.py`、`ember/current_v2_sections.py` 与对应测试；固定 SGLang fork 的 `decode_cuda_graph_runner.py`、`graph_shared_output.py`、`memory_pool.py`；合格 v2 `BinaryGraphFormat.h`、`CUDAGraphParallel.cpp`、`CUDAGraph.cpp` 及 `qualified-foundry-v2-build.json`。
- 契约影响：下一层须将 Framework 固定 graph 63 output 语义与 producer 当前 output 绑定，提供可真实阻止换代的 pin/epoch、peer push 参数和 native lease/handle 预检；CPU section round-trip 不构成可执行图回执。
- 计划复评：接受 CPU 拒绝门禁，但不得以此扩展为全模型免 capture 或收益结论。继续前先证明无完整 capture 的资源/attention plan 准备和逐节点当前 provider；若只能从目标完整 capture/归档取得，按任务停止此接缝并改显式 provider 或局部 lowering。
- 独立核验：Reviewer 直接对照固定 fork 与合格 v2 源码，复跑最小反例和定向测试。替代解释：CPU fake owner 回执可自洽，却不能认证 CUDA module、VMM/epoch、图执行或 Python 输出内存寿命。
- 资源清理：未启动 GPU、预约、SSH 或后台作业；不适用。

## Framework 适配器

`Graph63FrameworkResources` 从当前 runner/model、KV pool、request map、已准备的 decode buffers 和 `GraphSharedOutput._logits_buffers` 取 tensor；`CurrentTensorResources` 按 storage token/address/extent、view、dtype/device 建 lease 并在 catalog 查询时重读 source。固定 fork 的 `GraphSharedOutput.get_logits_buffer()` 确为缓存 `(max_rows,vocab)` backing 并返回前 rows view；`DecodeCudaGraphRunner` 在创建 graph state 和 buffers 后仍于构造尾调用 `capture()`。因此适配器本身没有隐式完整 capture，也没有提供可独立准备这些 owner 的生产路径。

初审发现：构造时校验固定 Qwen3 配置，随后 `require_current()` 曾只 pin model/KV/buffers/output owner，未重查 `runner.model_config`。原最小复现为 `r=build(d); d[1].model_config.vocab_size=50000; r.require_current(scope())`，曾打印 `ACCEPTED_STALE_CONFIG`。Framework 已在 `graph63_framework_resources.py:64-73` pin `model_config/hf_config` 对象并重查 model type、64 层、hidden 5120、vocab 151936、BF16；原复现现在报 `ValueError: current graph-63 model config ABI changed`，测试增加配置对象和字段换代负例。此发现关闭。

余留边界：`pin.require_current` 是外部协议，CPU fake 只证明代码会调用它。固定 fork 当前没有已实现的 graph-build 排他 pin；模型参数换代、KV resize、decode recapture、FlashInfer plan 重建及 process-shared output owner 变化须由真实 pin 阻止或先 drain 后换代。Foundry 的 `at::from_blob` 借用 output 内存；pin 还须覆盖所有 Python output tensor 的使用期，单纯图 drain 不足。当前适配器没有 attention plan/activation/VMM 或实际模型 provider。

## Runtime v2 section producer

`CurrentV2SingleGraph.produce()` 核对合格 v2 header/so 身份、代表结构 SHA、逐 node provider 集合与 scope、typed ABI hash、当前 binary SHA256/Foundry CRC64、symbol、launch/attrs、参数来源与 metadata；用 11 sections、168B node、12B edge、24B generator 等合格 v2 布局构造 CPU bytes。合成 kernel+event 用 `to_binary_for_cpu_test()` 经严格代表结构 parser round-trip。与合格 `BinaryGraphFormat.h` 和 `CUDAGraphParallel.cpp` 对照，section 顺序、kernel 字段偏移与 per-param/extra buffer 读取分支相符。`CUDAGraph.cpp:1614-1643` output callback 仅读 7 个字段并 `at::from_blob`；producer 另验证 `numel/element_size`。这仅检验格式和拒绝语义，未调用现有 path-based `.ert`/JSON fallback 或 `query_function_handle` 的 `abort()` 路径，也未编译 native 消费入口。

初审发现并修复两处：

1. `extra` 的 `parameter_spans` 曾允许 gap/tail。合成 16B ABI 使用 `((0,4),(8,4))` 曾返回 `ACCEPTED_GAP 16`；现在 `current_v2_sections.py:273-279` 要求每段 `start == cursor` 且最终覆盖完整 buffer，原复现报 `ValueError: invalid extra parameter span`，新增 gap/tail 负例。
2. `ValidatedCurrentV2Sections.require_live()` 曾只检查 catalog/registry，存放的 event/output/generator/allocator owner 失效后仍可序列化。现在 `:39-46,118-127` 要求同 `BindingScope` 的 `require_live(scope)`，并在 produce 结束及再次 CPU 序列化前重查 output/allocator/generator/event/function owner；原失效 output owner 复现现在报 `ValueError: owner lease expired`。这仍是 provider 声明，无法验证真实 CUDA lease。

### 下一 graph 63 接线门槛

- `current_v2_sections.py:_output` 当前仅要求 float32、`Single=1`、type/device/numel/element_size 与传入 `TensorView` 自洽；合成测试以 `topology_key='graph_63'` 和 `[1,4]` 输出成功。这适合通用小图 CPU section 测试，但**没有证明 graph 63 的 `[1,151936]`、stride `(151936,1)` 语义**。真实 graph 63 接入须把 Framework 的固定 `output_view(scope)` 或独立当前语义 `OutputSpec` 与 producer 核对，拒绝同结构却错误 output shape/stride；旧 rank output 指针不得作为当前输入。
- 当前 `_pack_argument` 对 `Field.owner != 'self'` 明确拒绝，因此 graph 63 的 129 个 push peer slots/multicast/epoch 参数无法生产；必须增加独立当前 peer provider/pack 与 `PushGroupReady` group receipt，并在图 replay 前由真实四进程 coordinator 确认全组。
- `KernelRegistry`/owner 的 CPU 合同只核对 provider 回执，不能证明 native handle 确属同一 binary/module/context 或 ABI。现有合格 `query_function_handle` 缺 hash/symbol 时 `abort()`，native 新入口必须在进入该路径前完成可返回错误的 preflight，持续持有 section/module/event/output/VMM/communicator leases 到 drain/destroy；旧 `start_graph_builds_impl(json_paths)` 不能作为无归档入口。
- 合成 11-section round-trip 和 graph 63 缺 1,095 个 provider 的拒绝是当前唯一运行证据。后续还需 current generator/VMM cursor、attention plan/workspace、activation、完整逐节点值及真实输出验证；当前没有非代表 rank 免完整 capture 或净启动/稳态收益证据。
