# CPU 契约 v1：三个 provider 的接缝

状态：主 Agent 采用的 CPU 实现契约；不改变已验收 Foundry 归档/默认 GPU 路径。生产 provider 和 CUDA 验收另计。

## 公共身份

`BindingScope(rank, world_size, group, generation, device, context, compatibility)` 来自 `ember.binding_identity`。generation 是调用方每次资源重建产生的新标识，不用 PID；device/context 是本地身份，不要求不同 rank 相同。跨 rank 要相同 group/generation/compatibility/world_size，不比较各 rank 本地 context。

## Framework：resource_manifest.py

- CPU 标准库模块，不 import torch/CUDA。声明 `StorageSpec(name, nbytes, dtype, alignment=1, initialization='external', alias_of=None, alias_offset=0)`；dtype 使用现有 TensorView 名称，另支持 uint8/opaque 工作区。支持集合、值域严格验证，不接受未知初始化策略。
- `Allocation(address, nbytes, owner, scope=...)` 是当前 provider 产物；owner 为持有对象，不序列化，scope 必须匹配当前作用域，未传或不匹配会在 materialize 拒绝，不给来源不明的裸地址自动补可信身份。`ResourceCatalog(scope)` 持有当前存储和初始化状态。
- `catalog.materialize(specs, provider)`：provider 的 `allocate(spec, scope)->Allocation`、`initialize(spec, allocation, scope)`、`release(allocation)`；已有外部模型 storage 可由 provider 返回并明确 lease 释放语义。按 alias 依赖排序；错误逆序回滚，不释放重复 alias 的底层 storage；拒绝未声明的重叠。
- `catalog.resolve(view: gemm_calls.TensorView, *, access='read')->int`：验证当前已初始化资源、dtype/storage view 合法性、extent/对齐、alias；opaque 不能任意伪装 tensor，uint8 原始存储的 view 转换须显式声明或拒绝。`catalog.require_live(scope)`、`catalog.close()`；重复 materialize 是否支持必须明确（首版允许拒绝）。
- `catalog.resource(name)` 返回只读当前资源信息（至少 address,nbytes,dtype,scope,initialized）；为其他 provider 的 workspace/表范围检查提供接口。scope 由 catalog 注入并校验，不信任外部旧 dict。
- 资源表可服务现有 GemmCall/TensorView；CPU 集成直接调用 catalog.resolve，不去修改旧 GPU binder 的资源代次。

## Runtime：kernel_registry.py

- `KernelRequirement(key, variants)`：variants 为每 rank 的 `KernelVariant(binary_sha256,symbol,abi_sha256)`；复用 graph_template.KernelVariant。另明确属性/编译配置兼容键，不只核函数名。
- `CurrentKernel(key, scope, variant, function, owner, attributes, compiler_identity)`：当前加载器产物，function/owner 不序列化；scope 精确匹配；attributes 与 compiler_identity 同 requirement 比较。字段默认值/具体 dataclass 排列由 Runtime 确定，并在报告给出用法。
- `KernelRegistry(scope).register(current)`、`.resolve(requirement)`、`.close()`；拒绝重复、不匹配/未知 rank variant、错误 ABI/属性/编译身份。持有模块直到外部 drain 完成后显式 close；本模块不声称 CUDA 同步。
- 提供到现有 KernelSpec/RankBinding 的桥接或示例，实际集成可读取 resolved.variant 和 function。二进制 hash 为 loader 校验后的 identity，不接受旧归档哈希自动充当当前函数。

## Integration：collective_binding.py

- 首版只支持已固定 BF16 TP4 push / graph-table pull 的 ABI，来源 `experiments/inspect_sglang_tp4_archive.py` 和本地 fixture，未知 pad/字段语义必须查实际本地源码，不猜。
- 公共 `CollectiveRecipe` 至少含 call_id、sequence、algorithm、input/output TensorView、nbytes、pull row；不含旧地址、旧 observation 或 IPC handle。
- `CommunicatorResources` 是当前 communicator provider 导出的 scope、push slots/epoch/stride、pull table/semaphores/buffers/容量及必须字段，生命周期保活/注销接口明确。可以持有进程本地值，但公共 recipe 不包含。
- 从 recipe + ResourceCatalog 解析注册输入，调用注入的 registrar 原生行为（CPU fake 用同协议）而非复制旧输入列表；注册结果验证完整 row/peer 覆盖和本地地址、失败撤销，再允许 pack 参数。
- 提供生成固定 80-byte push / 104-byte pull 的参数函数；复用精确符号白名单，不扩展未验收算法。CPU fixture 验证旧已知样本，以及新地址变化确实改变结果。
- 注入 registrar 的函数名和返回结构由 Integration 明确写报告，并尽快告知主 Agent；异常必须撤销，closed/unregistered/stale 状态不能 pack。

## 后续集成边界

三个模块不自行读取归档；主 Agent 提供 lineage/覆盖检查和 CPU 编排入口。CPU fake 只证明协议/序列化/拒绝行为，真实 allocator、compiler/module、IPC registrar 仍需适配与 GPU 验证。任何未实现 provider 都保持明确不支持，禁止旧数据 fallback。

整合实现为 `binding_pipeline.ProgramTemplate`、`bind_program`、`LocalMaterialization` 和 `require_group_ready`；新 CPU 配方文件只含语义，不读取 rank 目录或 sidecar。事件创建、allocator/generator、Foundry 输出 ABI 和网络 barrier 尚未由它实现。collective 结果作为真实打包 bytes 进入 CPU plan；同 rank 计算与通信必须使用同一个 ResourceCatalog；全组必须匹配完整 collective 配方 identity，pull launch 不得超过 communicator 声明的 semaphore 容量。

错误清理约定：provider.release / registrar.rollback / backend.destroy 在抛错后须可安全重试；成功返回才确认该 lease 已释放。调用方先完成 GPU drain 和 graph 销毁，再关闭通信/函数/内存资源；CPU 模块不会执行 CUDA 同步。取消异常也保留未释放 ownership。
