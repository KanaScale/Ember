# S1 graph 63 live bridge / Reviewer 结果

- 状态：独立审查及修复复核完成；**建议接受本 CPU gate 切片**。Framework/Runtime 报告属于设计调查，不是当前全模型绑定或 GPU 证据。
- 结论：原审查发现两项 Ready 契约漏洞，Integration 已修复；本 Reviewer 复跑原始负例均被拒绝。合格 v2 源码支持 Runtime 对 output callback、内存 section view 与旧入口 fallback 的陈述；尚无当前 rank 完整 producer、真实 workspace 回执或可执行单图。
- 改动：仅本报告；未修改被审代码、测试、其他专家报告或 canonical 文档。
- 验证：修复前 19 项测试通过但两个下述负例被错误接受；修复后同命令 22 项通过，两段原始复现分别报 `ValueError`/`AttributeError`。九份本地合格 v2 源与 `qualified-foundry-v2-build.json` 中 SHA256 逐一匹配。未运行 SSH、CUDA、模型。
- 证据：`ember/push_group_ready.py`、`tests/test_push_group_ready.py`、`ember/collective_binding.py`、`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-v2-source/` 及对应 build JSON；三份本任务专家报告。
- 契约影响：CPU gate 已核对完整 prepared recipe 与初始 mode/template identity；后续若 `CollectiveBinding` 内部实现变化，应提供公开只读 prepared snapshot。真实 CUDA 阶段另需当前 owner/epoch 的**可查询**回执及 graph receipt 与实际 graph/exec 绑定关系。
- 计划复评：可继续 Framework 资源准备/Runtime producer 的有界实现；目前不支持宣布非代表 rank 免完整 capture、全模型绑定或净收益。
- 独立核验：Reviewer 直接运行测试/最小复现，逐文件哈希核验实际 qualified v2 source，并抽查原始 C++/固定 SGLang fork；下述设计风险不能由 CPU 测试排除。
- 未完成 / 下一步：主 Agent 集成复验并决定真实 provider 接缝；当前 CPU gate 的两项原发现已关闭。
- 资源清理：没有 GPU、预约、SSH 或残留作业；不适用。

## 历史发现与修复复核

以下两项记录修复前的触发条件与独立复现；当前代码已修复，详见末节复核结果。

### P1 — 改动 prepared recipe 的 operands 后仍可通过 build preflight

`PushGroupReady._inspect()` 在 `ember/push_group_ready.py:146-155` 从可变的 `binding.recipes` 读取 recipe，但签名只含 call ID、序号、算法、row、字节数；随后 `binding.pack(call_id)` 从 `CollectiveBinding._calls` 中取 prepare 时旧 recipe。若同一 call ID/大小的 `input` 与 `output` 在 preflight 后被替换，签名及 packed bytes 均保持旧值，`begin_build()` 接受与调用者当前声明不一致的配方。`_source_refs` 只 pin `binding` 对象身份，不能发现它内部的 recipe 属性变化。现有测试只覆盖 call ID 改变或 push→pull，不覆盖相同 ID/大小下 operand 改变。

最小复现（只用现有测试 fixture；输出 `accepted_changed_recipe building`）：

```python
from dataclasses import replace
from tests.test_push_group_ready import PushGroupReadyTest
t = PushGroupReadyTest(); t.setUp()
g = t.gate().preflight(); b = t.ranks[0].binding
rs = list(b.recipes)
rs[0] = replace(rs[0], input=rs[0].output, output=rs[0].input)
b.recipes = tuple(rs)
g.begin_build()
print('accepted_changed_recipe', g.state)
t.tearDown()
```

建议：`CollectiveBinding.prepare()` 固化完整 immutable recipe snapshot，或 gate 在所有阶段核对每个当前 recipe 与 prepared `_calls` 的完整值/身份；跨 rank 语义签名应覆盖期望的完整 call 配方（其中本地地址不同，但 operand 语义与 view 仍须被校验）。加此负例，且确认 `record_materialized`、`commit_ready`、`require_ready` 同样 fail closed。

### P1 — `cpu-test` gate 可在原对象上改成 `cuda` Ready

`PushGroupReady.__init__` 在 `ember/push_group_ready.py:82-83` 暴露可写的 `mode`、`template_identity`；`_check_graph_receipt` 和 `commit_ready` 在 `:209-210,243` 读取的是当前属性，而非创建时冻结的预期值。最小复现：

```python
from tests.test_push_group_ready import PushGroupReadyTest
t = PushGroupReadyTest(); t.setUp()
g = t.gate().preflight()  # 初始 mode='cpu-test'
g.mode = 'cuda'
g.begin_build()
for i in range(4):
    g.record_materialized(i, t.graph_receipt(g, i))
print(g.commit_ready()['mode'])  # cuda
t.tearDown()
```

这不是实际 CUDA 伪造的证明，因为 `PushGraphReceipt` 本身是调用方声明；但它破坏了明确的 CPU/CUDA mode 隔离，并允许同一 gate 事后换模板身份。建议在创建时冻结/private-pin mode 与 template identity，所有状态转换只读原始值，拒绝后续属性赋值或核对不可变快照；加入 mode 与模板突变拒绝测试。真实 backend 仍要给出不可自行铸造的 graph/exec 完成回执。

## 原始证据与仍需解决的边界

- `qualified-v2-source/CUDAGraph.cpp:1586-1643` 的 SAVE 写入 9 个 tensor 字段，LOAD callback 只读取 `data_ptr,sizes,strides,dtype,device_type,device_index,requires_grad` 并以无 deleter 的 `at::from_blob` 返回借用 tensor；Runtime 报告对此修正准确。`numel/element_size` 要由新 producer 验证，output storage owner 的 pin 必须覆盖 Python tensor 的实际使用期，不能只到图 drain。
- `BinaryGraphIO.cpp:795-826` 的现有路径先尝试同名 `.ert`，再读 `.cugraph`；`BinaryGraphFormat.h:297-333` 的 `direct_owner/direct_views` 提供内存 view 机制，却不提供当前 rank producer 或严格 v2 section 验证。Runtime 建议的新单图入口需要明确绕开路径查找/JSON fallback；目前属于设计。`hook.cpp:4570-4607` 的 function lookup 在缺失时 `abort()`，故当前 hash/symbol/ABI 和 VMM cursor 必须先在可返回错误的门禁中验证。
- 固定 fork `decode_cuda_graph_runner.py:689` 在构造末尾调用 `capture()`；`flashinfer_backend.py:981-984` 注明 `fast_decode_plan` 依赖先前初始 plan 的 `_cached_module`。Framework 提议的无完整 capture 资源准备需要实际实现，并证明该 plan 在无完整 forward 下可建；仅创建 wrapper 不够。
- `PushWorkspaceReceipt` 的 `phase/zeroed/quiescent` 是一次性数据字段，`_inspect` 只比较冻结回执和 communicator 字段。实际 epoch/peer 可见性会随 warmup/replay 或重建变化；当前 Python owner 的 `require_live(scope)` 不观测设备状态。因此该 gate 只能作为 CPU 描述协调，不能把 `mode='cuda'` 回执或四个布尔声明当 native Ready。下一接缝应由真实 communicator provider 提供在 build/replay 边界重新读取的 epoch/peer 状态，graph receipt 应绑定对应 graph/exec 和本次 generation/build token，跨进程 coordinator 负责超时/abort/全组 drain。
- 旧 graph 63 rank 0 结构、129 push ABI 与旧 TP2/TP4 LOAD 是格式和可行性线索，不能填入当前 rank 的函数、参数、output、generator、VMM/activation 或 attention workspace。当前来源尚缺 1,095 节点真实逐项绑定；因此 CPU gate 修复后也仍是局部基础设施，无法作为整模型验收。

## 修复后的独立复核（2026-11-30）

- `PushGroupReady._inspect()` 现核对 `binding.recipes` 中每个 recipe 与 prepare 缓存 `_calls[call_id]` 的**同一对象身份**，逐项从当前 recipe 的 `TensorView` resolve 输入/输出并比较 `pack()` 字节；preflight 冻结 `binding.sequence_identity`，后续阶段重查。该实现封住原发现的同 ID/大小 view 替换，包括同地址但不同 shape 的 view。复跑第一段原始复现：`REJECTED unexpected graph 63 push call or size aborted`。
- `mode` 和 `template_identity` 现为只读属性，`_inspect()` 还比较构造时的 `_frozen_header`。复跑第二段原始复现的属性赋值：`REJECTED AttributeError cpu-test`。新增测试亦覆盖私有字段篡改；普通 Python 对象不能对抗主动同时篡改所有私有字段，但此处是 CPU 状态一致性合同，不是安全隔离边界。
- `python -m unittest tests.test_push_group_ready tests.test_collective_binding -q`：22 项通过，包含新增 3 项负例。审查没有发现新的 CPU gate 阻断项。`_calls` 是 `CollectiveBinding` 的私有实现，后续演化时需公共 prepared snapshot；当前 pin 依赖固定本地版本且缺失时 fail closed。
- 余留边界不变：`PushWorkspaceReceipt`/`PushGraphReceipt` 仍由调用方自述；`mode='cuda'` 字符串不认证设备完成，实际 epoch/peer 状态和 graph/exec owner 仍需 native provider 与跨进程 coordinator 证明。没有新 GPU/模型正确性或启动收益结论。
