# S0：原始证据、版本与剩余依赖

日期：2026-11-30。只读 SSH/SCP、标准库 CPU 文件审计；没有 import torch/FlashInfer、运行模型、访问 CUDA 或预约 GPU。原先缺失的历史 summary/provenance/release 已取回，旧 checkpoint 保持原样。

## 版本与取证范围

证据目录：[h20-2026-11-30-s0-binding-evidence](../../../../experiments/results/h20-2026-11-30-s0-binding-evidence/)。

| 材料 | 本轮确认 | 边界 |
| --- | --- | --- |
| operator-summary.json（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/operator-summary.json`） | 远端 `tp4-operator-lower-2026-11-30b/summary.json`，`all_passed=true`、`non_gemm_capture_backed=true`；含历史实现 SHA256 和 correctness/绑定统计 | 是历史合格 `copy` 版本汇总；没有重新运行模型或重新逐 token 比对，也没有把它归给当前 `linear`/新 CPU 代码 |
| operator-provenance.json（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/operator-provenance.json`） | Runtime ops SHA256 为 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310` | 与 server-identity.json（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/server-identity.json`） 本轮只读实际二进制哈希相同；不证明本轮新机制 GPU 能力 |
| claim-release.json（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/claim-release.json`） | 历史 claim `c_ee4ef9f273334555bf2a77a92b183d1f` 已释放，实际结束为北京时间 00:28:08 | 仅该历史作业；没有查询当前 GPU 状态或声称现在空闲 |
| 本地工作区 | `feature/cross-rank-graph-template`，HEAD `7d20f76`；已有 dirty/未跟踪代码保留 | 本轮未提交、未同步覆盖服务器 |
| 服务器工作区 | HEAD `5d244af84a7161af69cad218601badfcf7c2cc32`，大量 dirty/未跟踪记录已保存 | HEAD 不等价于实际实验代码；核对的八个关键工作文件 SHA256 与本地相同，包括 gemm_calls/binding、direct_template、bind/prepare/run 和 C++ reader/adapter 源码 |
| current-packages.json（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/current-packages.json`） | 既有环境 Python 3.12.16；torch 2.14.1+cu130、flashinfer-python 0.7.4、foundry-core 0.1.0rc5、sglang 0.0.0.dev0 | 通过 importlib.metadata 读取当前安装元数据，未导入这些包；不能据此回填历史 capture 时全部 driver/包身份 |

未完全取证：历史每个请求的全部 token 原始文件、新旧 adapter 的全部构建链、CUDA driver/toolkit 和所有第三方编译依赖。本轮未升级合格基线。summary 中的 `implementation_sha256` 指向 `gemm-resource-view-20261130-copy`；当前工作区一次遍历改动保持未 GPU 验证。

## 同一份完整归档的精确 CPU 清点

入口：[audit_operator_capture_dependencies.py](../../../../experiments/audit_operator_capture_dependencies.py)。对象为 `/home/kanascale/Ember/experiments/runs/tp4-operator-calls-2026-11-30c/save/archive`；逐一读取四 rank 的全部 64 图 JSON 和调用 trace。每图保存 graph/trace SHA256、实际节点类型、调用覆盖及剩余函数名称；辅助文件也记录内容哈希。它是旧 capture oracle 的审计，不是新模板生产器。

v1 清点（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/capture-inventory.json`） 保留；v2 清点（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/capture-inventory-v2.json`） 增加所有 kernel 的二进制 identity，未改动源归档。

四个 rank 的计数均为：64 图，72,131 节点（72,003 kernel、64 memset、64 event-record）；已覆盖六类调用占 47,168 节点，未覆盖 24,963。这里同版本、同形状集合相减，区别于此前将不同记录混算；数量只用于定位，不代表工作量或性能占比。

| 未覆盖内容（每 rank） | 节点数 | 下一提供方 / 状态 |
| --- | ---: | --- |
| fused-add RMSNorm / RMSNorm | 8,192 / 64 | Framework 算子语义与当前输出/alias；实际 provider 未实现 |
| attention / merge | 4,096 / 4,096 | Framework wrapper/plan/workspace + Runtime lowering；全 ABI provider 未实现 |
| push / graph-table pull | 4,902 / 3,354 | 本轮 CPU 公共配方、当前资源注册及打包已实现；真实 registrar 和图节点适配未接通 |
| embedding / all-gather / softcap | 各 64 | 当前编译函数及调用 provider；本轮仅函数目录/匹配契约实现 |
| event-record | 64 | 本轮 CPU 逻辑事件配方；实际 CUDA event/backend 未实现 |
| arange / fill / pow | 各 1 | 本轮新识别的初始化节点，必须补入配方清单；不能由旧算子家族列表自动排除 |

二进制清点没有缺失身份：跨 rank 不同的符号只有 `_vocab_parallel_embedding_kernel` 与 `_all_gather_kernel_inner`。embedding 各 rank 1 个不同 identity；all-gather **各 rank 2 个 identity、总计 8 个**，不能继续只按“每 rank 一种”理解。具体出现条件和编译 key 需要后续提供方确认，不能从 identity 数量推断算法或当前加载状态。

## 辅助产物与替代责任

| 实际旧输入 | 需要替代的契约 | 本轮状态 |
| --- | --- | --- |
| `region_layout.json`、`ember-model-resources.json` | 声明式 storage/alias/layout + 当前模型/VMM allocator | 资源目录和 provider 事务通过 CPU 验证；真实模型布局生产未接通 |
| `ember-tp4-pull-observation.json` | 公共 collective 配方 + 当前 tensor view + communicator + 原生 IPC/VMM registrar | CPU 解析/注册回执/参数打包通过；不复制旧列表；真实 registrar 尚缺 |
| `fatbin_entrypoint_packed.txt`、`fatbin_image_packed.img` | 当前编译产物、模块 lease、variant/ABI/compiler 身份 | 当前函数注册与 provider.load 边界已实现；没有实现真实 CUDA loader |
| `decode_graphs.json` | 公共 shape/算法分组和调度映射 | 当前路径仍沿用旧数据；新 CPU ProgramTemplate 不作为 Foundry manifest 使用 |
| `warmup_state.json` | 显式优化状态/初始化策略及兼容身份 | 尚未接通真实 warmup/tactic provider，不能视为共享常量 |
| 图内 `allocator_events` / `generators` | allocator 生命周期 / RNG 资源的显式 schema 与 backend | 尚未纳入新 CPU 程序格式；当前格式不提供这些字段，不能生成完整 Qwen/Foundry 候选 |
| 图内 `output_tensors` / dependencies / event nodes | 输出 TensorView、本地设备、完整 DAG/PDL、逻辑 event 与实际 backend | CPU 配方/范围/identity/依赖校验实现；未声明与 Foundry 输出 JSON ABI 等价 |

## 来源与观测门槛

`binding_provenance.validate_sources` 验证声明的来源 DAG 完整、无环且没有非代表 capture/未知来源；`bind_program` 将公共模板 identity 与 manifest 对应。它不是系统调用监控器，也不能证明 provider 说的来源真实。CPU 单文件生产/读取测试只证明该入口没有旧 rank 文件 fallback。

未来真实路径需独立记录：候选生产→所有子进程 LOAD 的 open/mmap 输入与哈希；模型 forward capture、局部 lowering capture 的 scope/节点/调用数；allocator/函数/通信回执及 generation；fallback/错误和全组 Ready。文件后缀、写死零计数和自行声明的 provenance 均不能替代这组证据。

计时边界维持：离线模板生成单列；启动覆盖 prepare/compile/lowering/register/bind/build/instantiate/等待/Ready/首请求；稳态检查不能增加每 token 绑定/IPC。后续同机并行墙钟与 GPU 边界由 Performance 任务预先固定，本轮没有性能结论。
