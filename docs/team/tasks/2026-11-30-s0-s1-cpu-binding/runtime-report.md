# S0/S1 / Runtime：当前 rank 函数目录与 CPU 验证

- 状态：本任务 Runtime CPU 实现完成，待主 Agent 集成和独立审查；GPU 暂停。
- 结论：新增当前进程函数资源目录，将公共逻辑 kernel/每 rank variant 要求与本地 function/module lease 分离。CPU 验证严格匹配 binary、symbol、ABI、compiler、属性和完整 BindingScope；此结果不证明 CUDA 加载、全模型无 capture 或性能收益。
- 工作位置：`D:\Ember`，`feature/cross-rank-graph-template`，HEAD `7d20f76` 加既有 dirty/未跟踪文件；未覆盖既有实现。
- 改动：仅 `ember/kernel_registry.py`、`tests/test_kernel_registry.py` 和本报告。共享 `binding_identity.py`、`graph_template.py` 只读。
- 验证：`python -m unittest tests.test_kernel_registry tests.test_graph_template -v`，独立审查与取消边界修复后 26 项通过（17 个目录用例、9 个原模板用例）；本地 Python 3.13。未运行 SSH、CUDA、GPU、模型或性能测试。
- 版本边界：沿用当前 graph_template 的 KernelVariant/KernelSpec ABI；没有更改 `.ert`/Foundry 二进制格式。远端驱动/库/二进制身份未重新确认，不推断旧集成过时、不升级依赖。
- 资源清理：CPU 单测只用进程内对象；无外部作业/预约。

## 接口与责任

| 接口 | 责任 |
| --- | --- |
| `KernelRequirement(key, variants, attributes=(), compiler_identity='')` | 公共逻辑要求；compiler_identity 必须非空，variants 完整覆盖当前 world size，每 rank 可不同 binary/symbol，但同一逻辑调用 ABI 必须一致 |
| `CurrentKernel(key, scope, variant, function, owner, attributes=(), compiler_identity='')` | 当前 loader 的结果；scope 精确匹配，function/owner 必须存在且不从序列化字符串恢复。owner 为持有模块的 lease |
| `KernelRegistry(scope, supported_attributes=(), release=None)` | 默认不接受任何未声明执行属性。release(current) 是当前 lease 的释放函数，若省略则 close 释放 Python 强引用；CUDA drain 由调用方负责 |
| `register(current)` | 接受已加载对象；成功后目录持有 lease，失败不接管调用方对象，不隐式加载/读归档 |
| `load(requirement, provider)` | 调用 `provider.load(requirement, scope)`；结果验证成功后注册，失败调用 `provider.release(current)` 回滚；若回滚失败，保留待清理 lease 并永久关闭执行入口，由后续 close 重试；provider 在返回对象前失败时负责自己的清理 |
| `resolve(requirement)` | 严格核对当前 rank 的 variant、compiler、属性与 scope，返回当前函数对象；缺失或关闭后失败 |
| `resolve_spec(spec, attributes=(), compiler_identity=...)` | 从现有 KernelSpec 验证显式参数 ABI，并解析当前函数；`KernelRequirement.from_spec` 同样可独立使用 |
| `variants_for(requirements)` | 先解析每一个当前函数，再生成既有 `RankBinding.kernels` 映射；拒绝重复 key 和关闭后使用 |
| `require_live(scope)` / `close()` | 用前校验相同资源代次，关闭后永久拒绝；close 逆序释放所有独立 owner，失败不阻止其他释放，失败 lease 保留强引用供后续 close 重试，已成功释放的不再调用；全部释放后幂等 |

同一个 owner 对象代表一个 module lease，多函数共享时仅释放一次。不能用同一个 owner 表示多个独立获得、需各自释放的引用；这种 provider 应给每个 lease 独立 owner wrapper。一个 owner 的 release callback 必须一致。

`provider.release` 必须允许异常后的安全重试，只有成功返回才确认释放完成；如底层动作可能“已释放但仍抛异常”，provider 必须自行记录该事实并让重试安全完成，不能让目录猜测 native handle 状态。

属性列表被复制并规范排序，拒绝重复和非法类型，不能通过修改输入 list 改变已登记契约。支持的属性名字由后端显式提供；native CUDA 属性的值域和设备支持仍由后端验证。本模块不凭属性名字声称支持 PDL 或 cluster 执行。

函数目录不验证每次 launch 的 grid/block：这些属于既有 KernelNode 与调用 lowerer，不能把函数注册通过当成 launch geometry 或完整 DAG 匹配通过。对应缺口继续由主 Agent 的完整绑定入口负责。

## CPU 反证覆盖

- 四 rank 相同逻辑 key、不同 binary 的合法选择；不读取任何 archive。
- 同符号但不同 binary、ABI、compiler 或执行属性时拒绝；缺失 rank variant、缺少函数、重复注册与重复请求拒绝。
- wrong rank/group/generation/device/context/compatibility 均拒绝；错误旧代次不能注册到新目录。
- provider 返回错误 variant 时释放返回的新 lease，且不留下可解析记录；回滚失败保留原失败与清理错误。
- 多函数共享 owner 只释放一次，关闭后不接受 resolve/register/空 variants_for；释放异常仍尝试其他 owner。
- weakref 检查目录确实保活模块，close 后无外部引用时可回收。
- 独立审查新增反证：close 暂时失败时 owner 仍被强引用，重试只清理失败项；load 验证与回滚都失败时，保留新旧两类 lease，关闭执行并允许后续清理，不重复成功释放。
- 取消边界：release 抛出 KeyboardInterrupt/BaseException 时同样保留失败 owner、继续尝试其他清理并用 BaseExceptionGroup 保留原错误；新增 rollback/close 两个取消回归。provider.load 尚未返回对象前的部分加载资源仍由 provider 负责。
- 现有 KernelSpec 桥接验证 variant ABI 与显式字段 schema 一致；未知/残缺标识和无效函数值拒绝。

## 贡献、限制与复评

该目录提供了从“保存的 rank binary 身份”迁移到“当前 loader 提供本地函数”的接缝，CPU 失败行为明确；没有自动改动旧六类绑定器，也没有实现 SGLang/Triton/FlashInfer 的实际当前模块 provider。实际 binary 字节、symbol 导出、context 与句柄所属关系必须由真实 loader 校验后报告，CPU 数据类不能认证 CUDA 对象。

`close()` 不做 CUDA 同步；所有使用目录返回函数的 graph 必须先由外部 drain/destroy。外部仍持有 CurrentKernel Python 引用时也不得在 close 后使用；未来执行入口应调用 `require_live` 并遵循统一生命周期。不能把复制出来的 RankBinding variants 单独当成本地函数存活证据。

建议继续主 Agent 的资源/通信集成及独立 Reviewer 审查。本轮没有性能证据；若真实 compiler/module 接口无法独立提供当前 rank variant，应保留不支持并回到 provider 设计，不能复制 rank 0 hash 或旧归档函数记录。

## 独立核验与未完成

- 证据入口：[函数目录](../../../../ember/research/kernel_registry.py)、[单测](../../../../tests/test_kernel_registry.py)、[既有模板](../../../../ember/research/graph_template.py)、[契约](contracts.md)。
- 独立审查：Reviewer `s1_cpu_review` 复现 P2：原 close/rollback 丢失失败释放对象，普通异常修复已获其复核；其追加的 KeyboardInterrupt 取消边界也已修复并新增两项回归，已通知复查。本报告不自行背书模型正确性。
- 未完成：生产 loader 适配、CUDA function/属性/geometry 实测、全模型旧归档禁用证明与收益验证；均不属于本任务已通过范围。
