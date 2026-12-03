# 2026-11-30-s1-real-providers / Runtime 结果

- 状态：切片 B 的代表图 v2 CPU 结构资格审查已实现并通过标准库测试；真实 rank-local producer、函数 loader 和 CUDA backend 未实现、未验证。
- 结论：当前 `ember-cpu-binding-program` v1 可描述并校验本地绑定计划，却不能直接交给固定 Foundry LOAD。最小生产路径需要公共完整 DAG/属性/拓扑与当前 rank 的已加载函数、参数、VMM/输出/生成器/事件资源，经过新适配层交给本地图构建；旧 `.ert` 只是 capture 来源的 section view。
- 改动：新增 `ember/representative_graph_source.py` 与 `tests/test_representative_graph_source.py`，只更新本报告；没有改其余代码或 canonical 文档。
- 验证：`python -m unittest tests.test_representative_graph_source -v` 六项通过，顺序运行 `python -m compileall -q ember/representative_graph_source.py tests/test_representative_graph_source.py` 通过；本地固定源码/哈希核对及主 Agent 的远端只读 CPU 元数据抽样。未编译 C++、未启动 CUDA/模型/GPU。
- 证据：下列精确源码位置；graph-metadata-samples.json（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/graph-metadata-samples.json`） 为主 Agent 远端抽样记录，非本专家独立远端重取。
- 契约影响：需主 Agent 增补 Foundry 生产 ABI、函数哈希对应关系、完整 DAG 来源、VMM/输出/生成器生命周期；不应把 CPU `ProgramTemplate` 文档标记为 `.ert` v1/v2。
- 计划复评：继续限定一个图的无目标 rank 归档 producer/backend 切片；若核心元数据仍仅能由目标 rank 完整 capture 获得，停止该路径并改上游显式资源接口。CPU 编译/格式通过不能判为模型完成。
- 独立核验：C++ 三文件与 `prepare_foundry_direct_template.py:8-12` 的固定 SHA256 相同；fixed Foundry `hook.cpp` 的 loader 接口已核对，但真实服务器已安装构建及其当前 module 未在本任务内核对。需 Reviewer 对照远端构建身份及输出/拓扑原始文件。
- 风险、失败尝试与已排除原因：无失败尝试。不能由函数名、64 位 archive hash 或 64 位值外观推断 SHA256/ABI、资源指针语义；未知字段和未支持属性须失败。
- 未完成 / 下一步：主 Agent 协调 Framework/Foundry provider 契约后，另行授权真实 rank-local producer、C++ reader 版本拒绝和本地 backend；GPU 正确性另行预约验收。
- 资源清理：未创建进程、临时文件或 GPU 预约，不适用。

## 切片 B 实现与边界

`ember/representative_graph_source.py:read_representative_graph` 只读取调用者显式指定的一个 `.cugraph`；解析前解析 symlink 并核对所在 `rank_N` 与 `representative_rank`。没有目录扫描、JSON fallback 或 `.ert` 生产。只接受固定 Foundry v2/11 section/168 字节节点/12 字节 PDL 边、完整 kernel attribute flag 且缺失属性数为零。逐节检查目录顺序、长度、8 字节 padding、存在 flag、未知 flag；逐节点检查唯一 ID、合法类型、kernel launch、函数名字符串范围、参数区间、属性 flags 与保留数据；逐边检查端点、重复、自环、环及已核验的 `(0,0,0)` 默认边或 `(1,0,1)` programmatic 边。其他 PDL 编码的合法性无法从固定 C++ 这三文件证明，当前选择明确拒绝，待 CUDA/固定 fork 证据再扩展。

返回 `RepresentativeGraphStructure` 只含静态节点几何、函数/节点/公共属性、完整边、结构 SHA256 与源文件 SHA256。结构哈希排除旧 binary hash、函数名、参数和地址；`requires_local` 明列当前 rank 的函数/ABI、参数、memset/memcpy、事件、输出、allocator/VMM、generator、collective/attention 缺项。它只是结构资格审查：单图即使合格，也不能证明每条语义边均由 SAVE 完整保留，更不能证明 rank-local 资源已获得。

`tests/test_representative_graph_source.py` 的六项标准库测试覆盖合成合法 PDL 图、旧 hash 改动不影响公共结构哈希、版本/flag/长度/属性/参数/端点/未知编码/空多节点 DAG 拒绝、rank 与 JSON fallback 拒绝。现有大 `.cugraph` 未在本地工作区；测试只读固定 `binary-topology-inventory.json` oracle，确认每 rank 55 个 JSON member 省略边但同名二进制仍有边，每 rank 合计 72,067 条。该测试**没有**把真实图字节送入本 parser，也没有 GPU 证据。首次并行运行 `unittest` 与 `compileall` 曾碰到 Windows 同一 `__pycache__` 输出竞争，顺序重跑 `compileall` 成功，非代码失败。

## 固定基线与现存接缝

1. 本地固定源码 `experiments/runs/direct-template-source/{BinaryGraphFormat.h,BinaryGraphIO.cpp,CUDAGraphParallel.cpp}` 的 SHA256 前缀分别为 `1854cda6`、`951a4091`、`5d6a94c3`，与 `experiments/prepare_foundry_direct_template.py:8-12` 的严格 patch 前提一致。该 patch 在 `:52-67` 把 `.cugraph` 读取接到 `.ert` reader，并仅把部分函数查找改为 `kernel_binary_hash(index)`；它不是无需完整 capture 的 producer。此前“本地快照未见 loader”只适用于 `direct-template-source` 三文件；本地 `experiments/runs/foundry-main-fixed/csrc/hook.cpp` 已提供定义，见下条。实际服务器构建仍须独立核对。
2. `ember/direct_template.py:48-66` 将旧 `.cugraph` 的 0–10 节拆为公共 `.ets` 与 rank `.erb`：rank 拥有参数字节 4/5、输出 JSON 9，另有每节点的 64 位 kernel hash 12；`create:148-206` 明确遍历四 rank 全部图并复制 sidecars。C++ `experiments/direct_template_reader.inc:54-146` 只认 descriptor 1/2、world size 4，映射 section，不组装完整 `BinaryGraphFile.data`；格式 2 只覆盖 memset。`materialized=0` 表示避免完整文件内存重组，**不表示免 capture 或免目标 rank 历史参数**。
3. `ember/binding_pipeline.py:1-5,83-143,277-360` 的 CPU 文档/`BoundProgram` 含 typed kernels、当前 catalog 地址、函数对象、辅助节点与输出 view；`LocalMaterialization:363-444` 已约定 `backend.materialize/destroy/rollback`、owner 和 drain 后销毁。`ember/kernel_registry.py:84-125,164-245` 约定 provider `load(requirement,scope)`/`release` 与 live module lease，仍没有 CUDA loader。这里是新 backend 的候选入口，不是已有可执行 Foundry 接口。
4. Foundry 原生路径在 `CUDAGraphParallel.cpp:2258-2306` 以 graph 路径逐个调用 `read_binary_graph_file`；`2330-2378` 取生成器、allocator、输出；`2774-2804` 从完整二进制建 template 并实例化，`2902-2924` member 改写共享 builder 图后各自实例化。`BinaryGraphFormat.h:38-65,116-198,259-272` 的 v2 节点表包括每 kernel 的函数名/64 位 hash、几何、函数/节点属性、两种参数布局以及 event flags；依赖记录含 PDL `from_port/to_port/edge_type`。`CUDAGraphParallel.cpp:1464-1580` 解参数、查函数、设置属性，`1838-1889` 将 v2 edge data 加入 CUgraph。新 producer 必须保留精确 ABI、每节点属性和完整边，不能把未知属性丢弃。
5. 函数接缝现为 `CUDAGraphParallel.cpp:400-410,1464-1479,2028-2032` 的 `query_function_handle(uint64_t binary_hash, function_name)`，返回 `CUkernel` 或 `CUfunction`；`BinaryGraphIO.cpp:168,557` 仅把 `kernel_source_binary_hash` 作为 uint64 保存/恢复。`foundry-main-fixed/csrc/hook.cpp:535-541` 的 `compute_hash` 明确是 Boost CRC64（poly `0x42F0E1EBA9EA3693`、init/xor 全 1、输入/输出 reflect），`:921,1026` 对当前 binary bytes 求值，`:1666,1750` 以该值登记 module/library handles，`:4613-4640` 按 hash 与函数名查找；`foundry-main-fixed/csrc/CUDAGraph.cpp:1540-1578` 在 SAVE 查询来源 hash。新 CPU `KernelVariant` 为 binary/ABI 的 SHA256（`ember/graph_template.py:63-79`），`KernelRegistry` 要求 current function/owner/compiler 身份（`ember/kernel_registry.py:14-19,84-108,190-218`）。provider 必须在**同一份当前 binary bytes**上分别验证 CRC64、SHA256、符号和 ABI，并保留 module lease 至 graph/exec drain；不允许截断 SHA256 当 CRC64。历史 all-gather 每 rank 有两种 hash（`docs/team/tasks/2026-11-30-s0-s1-cpu-binding/s0-evidence.md`），需求 key 必须区分具体调用/variant。

## 元数据兼容与最小切片

| 项 | 当前证据 | 新生产器的明确责任 |
| --- | --- | --- |
| 完整 DAG/PDL | `CUDAGraphParallel.cpp:2625-2679` 明言 topology key 不含边；exec-share 用每图 `.cugraph` 的 node types + **完整 dependency table** 细分同组。主 Agent 抽样：graph_25/26/38/39 JSON `dependencies=[]`，同名 v2 `.cugraph` 仍有 1094 或 1158 条边；graph_0/63 JSON 有边。 | 这些 member JSON 边被省略的解释与 C++ 注释一致；确切 SAVE 剥离代码未在本地快照看到，标为推断。模板 DAG 必须来自合格的代表二进制或等价显式完整 DAG，并逐图校验 node count/type/edge ports；不能从空 JSON 生成无边图，也不能只依赖 `topology_key`。 |
| 输出 | `CUDAGraphParallel.cpp:1940-1970,2368-2376,3018-3022` 需要 `{type,tensors[]}`，逐项走 `reconstruct_fn`。抽样输出含 `data_ptr,sizes,strides,dtype,device_type,device_index,requires_grad,numel,element_size` 且 rank 专属。 | `BoundProgram.outputs` 只有 name/address/shape/stride/dtype/device（`binding_pipeline.py:358-360`）。需 Framework 当前 tensor 与真实 dtype/device enum、alias/stride/extent、owner/generation，按 Foundry ABI 重建，不复制旧 section 9。 |
| allocator/VMM | `CUDAGraphParallel.cpp:2364-2369,3018-3021` 从 section 8 取 JSON 并调用 `replay_hook_events_from_json`；抽样含 `start_base_addr` 和 alloc 事件。 | 当前 `ResourceCatalog` lease 只校验资源范围（`ember/resource_manifest.py:166-254`），没有生成/回放 Foundry allocator 事件的保证。需显式 VMM 布局、顺序、arena、start cursor 和生命周期；若采用当前 allocator 直接物化，必须证明它与 LOAD 指针和回放次序兼容。 |
| generator/event | `CUDAGraphParallel.cpp:2338-2357,2989-3017` 先 suspend allocation region 注册 generator，再 replay allocator；`1490-1604` 按 event ID/flags 创建并由 graph owner 持有 event。主 Agent 样本 event flags=2，每图有 generator。 | CPU `EventRecipe` 只认 0/2（`binding_pipeline.py:37-42,187-193`），但未创建当前 CUevent；新 backend 须建立 graph 作用域 ID/flags 和 destroy/drain。generator 的 ID/seed/increment 与注册时序须来自当前 rank provider，不能只复制代表值。 |
| 属性与函数 | `BinaryGraphFormat.h:68-74,116-174` 仅 `FLAG_COMPLETE_KERNEL_ATTRS` 时二进制模板齐备；`CUDAGraphParallel.cpp:2615-2622,2817-2848` 否则回退 JSON。 | 本切片要拒绝缺少属性、未知 ext flags 或需 JSON fallback 的模板；不以部分 node attrs 冒充全 ABI。 |

**建议的最小可证伪切片**：选一张经完整 DAG/属性核验的代表图，只把其 node IDs、类型、完整 edge data、静态几何与已声明的 ABI/属性作为公共只读结构；目标非代表 rank 不打开自己的完整图/节点归档。Framework/Foundry provider 在当前进程提供 tensors/VMM、RNG、collective 注册和已编译 module；`bind_program` 形成 rank-local `BoundProgram`。新适配器直接以该结构及当前 owner 构建本地 CUgraph，或生产新的严格版本 section view 给现有 `build_template_graph_binary`；应复用 `prepare_graph_shell` / generator 注册 / allocator replay / output reconstruction 的已验证顺序，绝不能把旧 rank 归档展开再称直接加载。首个 CPU 门禁对缺失 allocator/output/generator、hash/ABI/geometry/属性不符、空 DAG、PDL 丢失、owner/generation/范围不符做拒绝测试；再到 GPU 单图、全模型。若选新 `.ert` 格式，Python producer、C++ reader 和版本拒绝测试须一起交付。

**无法由 CPU 证明**：当前模块实际装载及 `query_function_handle` identity、VMM 指针与 allocator cursor 相符、CUDA 图属性/PDL 可接受、event 生命周期与 RNG 正确、模型输出和端到端收益。固定源码/抽样只证明输入格式及缺口，不能把 rank-local 旧 `.erb` 成功 LOAD 归为新 provider 成功。
