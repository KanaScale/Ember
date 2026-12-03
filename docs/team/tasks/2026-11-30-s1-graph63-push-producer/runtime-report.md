# S1 graph 63 push producer / Runtime 结果

- 状态：CPU 接入完成，待独立 Reviewer 核验；native/CUDA/模型尚未实现或验证。
- 结论：明确的 `CurrentPushNode` 从 `PushGroupReady.current_packed(rank,sequence,call_id)` 取得当次 80B，写入 v2 per-param section 4；不设可输入的 packed bytes 字段。独立 `PushCallNodeSpec` 固定节点到 call/sequence，检查连续序号与 DAG 顺序；`required_output_view` 独立于 `CurrentOutput.view` 必填并逐字段相等。真实 graph 63 仍缺其余 kernel/current plan/VMM/native provider，不能据此声称全图已绑定。
- 改动：仅 `ember/current_v2_sections.py`、`tests/test_current_v2_sections.py` 和本报告；未动 Integration、固定 fork、C++ reader、canonical 文档。

## 接口与拒绝

- Push 节点必须有当前 `KernelRequirement`/binary bytes/同 scope module lease；SHA256、Foundry CRC64、geometry/函数属性仍经原 CPU producer 检查。其 symbol 精确等于固定 fork `PUSH_SYMBOL`，ABI hash 精确等于 `collective_abi_identity('push')` 对 `<QQII6QI4x`/TP4 BF16 的声明。producer 仅接受真实 `PushGroupReady` 对象的当前 `(rank,sequence,call_id)` 查询；gate 在 `building`/`ready` 重检四 rank 129 个 recipe、workspace/owner/epoch。取得的 immutable 80B 作为**一个 per-param 参数**写入 section 3/4。其他 kernel 的 peer `Field` 仍拒绝，原有 typed local 参数路径不受此特例扩张。
- `required_push_nodes` 是另一份明确 node ID、sequence、call ID 的语义声明；集合必须与 `CurrentPushNode` 完全一致，序号从 0 连续、无重复，每对相邻 push 的 DAG 必须存在先后可达路径。gate 的 template identity 必须等于代表结构 SHA；producer 的 scope/rank 必须与 gate 公开 `current_scope(rank)` 返回的当前 rank scope 相同；产物复用前也重查该 scope。产物后续使用前重新查询 gate 并比较 bytes，已 abort、关闭或资源变动不能继续 CPU 序列化。node↔call 语义声明仍需由上层真实调用 lowering 独立产生，不能由旧 rank 参数猜测。
- `required_output_view` 必须是外部独立传入的 `TensorView`，其 resource、offset、shape、stride、dtype 与 `CurrentOutput.view` 完全一致，并由同 scope live catalog 解析。真实 graph 63 接线应传 `Graph63FrameworkResources.output_view(scope)`；当前没有完成该模型接线或 output owner 的实际 GPU 生命周期验收。
- 过期/错误 gate、错 rank/scope/template、错 symbol/ABI、call ID/序号错位、缺映射、缺 output spec/任一字段差异均在 section 生成前拒绝。producer 没有旧 payload 路径，旧 rank 节点归档仍不能作为参数来源。

## 验证、限制与复评

- 本地 Windows CPU：合成两 push 节点在 rank 0/1 生成各自不同的 80B 参数；错 symbol、ABI、顺序、独立 output view、尝试手动注入 packed 字节均拒绝；新增 generic `CurrentKernelNode` 使用 `PUSH_SYMBOL` 绕过 gate 的 Reviewer 负例，现强制拒绝，非 push peer 字段也继续拒绝。真实 graph 63 在缺其余 current provider 时仍拒绝。`python -m unittest tests.test_current_v2_sections tests.test_push_group_ready tests.test_collective_binding -q` 共 **39 项通过**；新增错 push scope/generation 与产物生成后 gate abort 再序列化拒绝。无 SSH/GPU。
- 本切片只证明 CPU 数据来源和拒绝语义。`PushGroupReady` 的 workspace/peer 可见性回执仍是 Python provider 声明；本 producer 不做 native IPC、barrier、模块 handle lookup 或 CUgraph 构建。每个 push 取值重检四 rank 129 调用；主 Agent 在 Windows fake fixture 上单次测得 rank0 的 129 次 `current_packed` 合计 **2413.48 ms**，producer `require_live` 还会重查 129 次，真实 tensor catalog 可能更贵。此数不是服务器同机或模型启动计时，不能推断净收益。当前 guard 不削弱。后续仅在真实 owner pin/单调 epoch 可冻结全部换代路径后，考虑 gate 一次性批量验证并返回与 scope/generation/template/recipe identity 绑定的不可变 129-pack snapshot；producer 在 build/Ready/replay 边界校验 token 和 epoch，失效整组 abort，且服务器同机测量批量检查成本。若无法证明 pin，不做批量缓存。
- 契约影响：请主 Agent 把当前 push pack 与独立 output spec 作为受限 CPU producer 入口，而把 966 个其余 node、真实 plan/activation/VMM/generator、native 单图与 output owner pin 列为未闭环。`required_push_nodes` 必须来自当前语义 lowering，不得从旧归档构造生产映射。
- 独立核验：待新 Reviewer；旧 rank 0 的 push 单参 80B 只用于 ABI oracle，不作为本测试的 rank payload。合成 gate 来自当前 CPU fixture，不证明服务器当前 CUDA communicator。
- 风险/未完成：已改用 Integration 新公开的 `current_scope(rank)`，不再读取 gate 私有 `_ranks`；该接口仍只提供 CPU 回执，不认证 native communicator。Reviewer 发现的 generic push symbol 绕 gate 已修复；其他 peer 参数仍拒绝，真实 graph 63 不能运行。
- 资源清理：未用 GPU/SSH/外部作业；保留既有 dirty/untracked 文件，测试临时目录自动清理。
