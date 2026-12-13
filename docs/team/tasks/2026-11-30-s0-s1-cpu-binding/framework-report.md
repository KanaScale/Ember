# S0/S1 / Framework：声明式资源物化与当前资源目录

- 状态：本任务范围 CPU 实现及验证完成，待主 Agent 集成与独立 Reviewer 审查；GPU 暂停。
- 版本：`D:\Ember`，`feature/cross-rank-graph-template` / `7d20f76` 加既有 dirty/未跟踪成果。新增文件，不改旧 binder、capture 路径或默认 GPU 行为。
- 结论：资源规格先声明，再由当前 provider 分配、初始化并原子发布。显式 alias、实际 provider scope 回执、dtype/strided extent、生命周期失效和异常回滚均有 CPU 验证；这不证明真实模型物化或 CUDA 初始化成功。
- 改动：[resource_manifest.py](../../../../ember/resources/resource_manifest.py)、[test_resource_manifest.py](../../../../tests/test_resource_manifest.py)。仅这两个实现/测试文件及本报告由本任务写入。
- 验证：`python -m unittest tests.test_resource_manifest tests.test_gemm_calls tests.test_decode_resources -v`，Python 3.13，本地 CPU，24 项通过（新模块 16、原有 GemmCall 3、decode resources 5）。没有 GPU、SSH、编译、模型或性能实验。
- 资源清理：测试仅使用确定性 CPU provider；无 GPU 预约或后台作业。测试中的 lease 释放/失败重试行为均有检查。

## 已有工作与复用边界

阅读了任务包、主方案、Runtime 审计、`gemm_calls.TensorView`、`decode_resources` 及相关测试。复用 TensorView 的 dtype、shape、stride 和完整占用范围计算；没有另起一套 tensor view schema。现有旧 binder 的 graph-arena、PID generation 和 `_owners` 仍保留，本模块是新 CPU 契约，不冒充旧路径已迁移。

`decode_resources` 的“准备资源”与“请求 plan 已就绪”分离仍适用；本模块只管理声明的 storage 与初始化完成回执，不生成 attention plan，也不证明内容满足模型算子语义。当前远端 allocator/fork/overlay 版本未在此任务重新核对，不据本地协议测试认定它们兼容。

## 已实现 API 与责任

| API | 行为 |
| --- | --- |
| `StorageSpec(name,nbytes,dtype,alignment=1,initialization='external',alias_of=None,alias_offset=0)` | 无地址的 storage 声明；合法 dtype 为既有 TensorView 四种及 uint8/opaque；初始化策略仅 external/zero/workspace；检查字节大小和幂二对齐 |
| `Allocation(address,nbytes,owner,scope=None)` | provider 归还当前 lease；materialize 要求 scope 为当前 BindingScope，None/错误 rank/device/context/group/generation/compatibility 均拒绝；owner 必须存在 |
| `ResourceCatalog(scope).materialize(specs,provider)` | 先完整验证 alias DAG，再分配和初始化；全部成功后才发布 live 目录；materialization 已进入 provider 后失败则关闭，不允许原 catalog 重试绑定 |
| `provider.allocate(spec,scope)` | 返回 Allocation，必须附实际当前 scope；如果在返回 lease 前失败，provider 负责自己的部分分配清理 |
| `provider.initialize(spec,allocation,scope)` | 正常返回 None 表示初始化契约满足；异常或错误返回值均触发回滚。真实后端必须验证实际 storage dtype、device/context 和内容；CPU catalog 不检查 GPU 内存 |
| `provider.release(allocation)` | 释放本次 lease。外部模型 tensor 可以借用已有 storage，release 只解除借用；实际所有权由 provider 明确，不强制销毁模型 |
| `catalog.resolve(view,access='read')` | 复用 TensorView；支持 read/write/readwrite；检查初始化、dtype、完整 stride extent、自然对齐；写视图采用保守 non-overlap 判定 |
| `catalog.resource(name)` | frozen ResourceInfo：name/address/nbytes/dtype/scope/initialized/alignment/alias_of/root；是 live 目录的只读快照，不是可脱离目录永久使用的句柄 |
| `catalog.require_live(scope)` | 完整当前 scope 相等且状态 live，否则拒绝 |
| `catalog.close()` | 调用方先 drain，模块不自行同步 GPU。立即失效目录并逆序释放；所有 release 都尝试，失败 lease 保留，后续 close 只重试失败项，不重复释放成功项 |

额外只读属性 `scope`、`state`、`names`、`declarations` 便于主 Agent 编排和报告；names/declarations 只在 live 时可用。

Allocation scope 由原始三字段契约强化而来，已得到主 Agent 明确采纳并已通知 Integration；没有自行修改共享 `binding_identity.py` 或 canonical 接口文档。

## 关键正确性与失败边界

- Alias 依赖排序与环、重复名、缺 parent、越界在调用 provider 前拒绝。显式 alias 不分配、不初始化第二份资源、不重复 release；多个 alias 可共享同一 root。
- uint8/opaque arena 不可直接当 BF16 TensorView；必须声明 typed alias。对已有 typed storage 的 alias 不能悄悄更换 dtype；typed alias 的地址、偏移和大小需按类型对齐。
- 不同 root 的分配实际区间重叠被拒绝；同一个 Allocation 对象重复返还被拒绝并只释放一次。别名关系不能靠地址碰巧相等推断。
- 初始化失败不向外公开部分目录；provider 初始化回调中查询或 close 正在 materialize 的 catalog 也明确拒绝。回滚错误与原始错误同时保留在异常组里。
- 全部资源 scope 由 provider 回执核对后固定；仅当前 catalog 的 scope 相同不足以掩盖错误 provider 回执。资源代次由主编排方每次重建生成，本模块不使用 PID。
- 同一地址的新 generation 必须用新 catalog；旧 catalog 已关闭则失效，使用旧 generation 查询新 catalog 也失败。相同地址不能代表旧资源仍存活。
- `read` 允许有重叠的合法 stride 视图；`write/readwrite` 仅接受能用保守 stride 判据证明无重叠的视图。某些复杂但实际不重叠布局可能被拒绝，首版不提供任意 stride 推理。
- 地址快照或 Allocation 不能被序列化后当作当前资源证明。当前模块没有文件读取或历史归档 fallback 入口，但 provenance 的整个上游真实性仍由主 Agent 的来源审计与实际 provider 证据负责。

## 计划复评、风险与下一步

本轮结果支持将资源声明和物化从旧 capture 的副作用中拆出，CPU consumer 可明确拒绝过期或未就绪输入，值得接入新绑定入口。剩余工作仍包括：真实模型临时 storage/alias 的完整声明、真实 VMM/tensor provider、attention 初始化内容/请求计划、实际 CUDA drain 与释放，以及资源来源证据。不能从回调成功外推这些已完成。

下一步由主 Agent 与 KernelRegistry、CollectiveBinding 集成并运行跨模块负例；Reviewer 独立检查错误回滚和资源代次边界。无本任务代码阻塞；真实 allocator 与全模型 GPU 验收继续未验证。
