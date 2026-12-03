# S1 graph 63 current producer / Runtime 结果

- 状态：**部分完成**；合格 Foundry v2 的严格 CPU section producer 已可构造受限单图，但真实 graph 63 缺当前逐节点提供者，且没有 native LOAD/模型运行证据。
- 结论：`CurrentV2SingleGraph.produce()` 只接收 `RepresentativeGraphStructure` 和当前 `BindingScope`、`ResourceCatalog`、`KernelRegistry`、逐节点 kernel/event、单个 current output、generator、VMM 回执；拒绝遗漏和不支持类型。合成 kernel+event 图生成 11 个 v2 section，并与代表结构 parser 作结构 round-trip。graph 63 的 1,095 节点结构输入在缺 current providers 时明确拒绝；不能将该 CPU 验证解释为目标 rank 已完成全模型绑定。
- 改动：仅新增 `ember/current_v2_sections.py`、`tests/test_current_v2_sections.py` 与本报告。未修改现有 `.ert`、Foundry C++ reader、固定 fork、canonical 文档或其他专家文件。

## 已实现的受限合同

1. 绑定合格 `foundry-operator-runtime-20261130b` v2 header SHA256 `ce44b14b...`、so SHA256 `49df293a...`，producer schema 版本 1；拒绝版本/构建身份不符。输入没有目标 rank archive/path/JSON fallback 字段，也不读取任何文件；代表结构必须由调用者先以严格 parser 获取并核对 `structural_sha256`。结构域只取 `StructureNode` 的 ID/type、launch、函数/节点属性、DAG/PDL 与 common attrs，**不接触代表原 node 参数/hash/输出/VMM/generator**。
2. 每个 kernel 必须有当前 `KernelRequirement`，在 live `KernelRegistry` 解析到当前 module lease；从提供的**当前 binary bytes**重算 SHA256 和 Foundry CRC64/XZ，并与当前 variant SHA256、symbol 和 typed argument ABI hash 对齐。launch/函数 attrs 与代表结构显式核对。参数由 `Argument` 的 resource/scalar/constant/padding 字段全覆盖打包：resource 只从同 scope live catalog 取地址及范围，scalar 集合精确匹配；支持 per-param 与 extra buffer 的显式 span；extra spans 必须从 0 连续覆盖全部 buffer，未消费 gap/tail 一律拒绝，padding 也须作为 typed ABI 字段声明。当前 ABI 与 native loaded module 的实际字节/handle 关系仍是 provider 声明，不能由 CPU 独立观察。
3. Event record/wait 仅用当前 event ID、flags、scope、owner；重复逻辑 ID 必须同 flags/owner。output 仅允许当前 `float32` 单 tensor，字段从当前 `TensorView`/catalog 生成；验证 dtype enum=6、CUDA device type=1、scope device、`numel=prod(shape)`、`element_size=4` 与 strided storage extent。output/allocator/generator/event/function owner 必须提供同 `BindingScope` 的 `require_live(scope)`；producer 末尾及产物再次序列化前均重查 lease，scope 含 generation。**这仍只是 CPU owner 合同；跨 Python tensor 使用期的真实 pin 协议尚无实现**。Generator 要求预期数量（graph 63 固定 1）的当前 state ID/seed/increment/scope/owner。Allocator 要求当前 VMM region/cursor/start/owner 且 `events=()`、`start==cursor`，不复制旧非零地址。
4. 生成 v2 header、11 个 section、NodeTable 168B、Dependency 12B、ParamIndex 8B、Generator 24B、完整 metadata JSON；`to_binary_for_cpu_test()` 仅供离线 parser round-trip，不是 LOAD 文件生产 API，输出不能被宣称为已验证的 CUDA graph。显式检查结构重复 ID、边端点/PDL/环、section/属性范围及 current provider 集合。

## 有意拒绝与未实现

- `NODE_MEMSET`、`NODE_MEMCPY`、`NODE_EMPTY`、非空 allocator events、peer rank 资源字段及非 float32/多 tensor output 均拒绝；需要独立的完整当前 provider、ABI 与生命周期合同后扩展。graph 63 的 push 参数含 peer workspace/slot，当前 producer 不支持；**即使有 1,094 个 kernel provider，也不能靠本代码完成 graph 63**。FlashInfer plan/activation/VMM 的真实当前来源、129 push 组 Ready 与 output owner 的真实 pin 仍需跨层接线。
- 本模块未实现 native C++ 严格单图入口、safe `hash→module→symbol` lookup、CUgraph/exec/event 事务生命周期或服务器 build 适配；现有 `start_graph_builds_impl(json_paths)` 仍可能读取 `.ert`/`.cugraph` 并 JSON fallback。本 producer 既不调用它也不证明该旧入口已改变。
- `RepresentativeGraphStructure` 是 CPU dataclass；调用者须从已鉴权的代表 v2 `.cugraph` strict parser 获取。CPU registry/catalog/allocator 与 owner live 回执是 provider 声明，不能独立证明 CUDA module、VMM cursor、实际 GPU 映射或 Python output tensor owner 的持续有效性。当前二进制 bytes 每节点计算 SHA/CRC 可能增加启动成本；真实 provider/复用身份及同机计时前不得宣称收益。
- 此切片没有 graph 63 的当前 rank 参数，因而 `produce()` 不应也没有“自动补齐”旧参数。失败是符合预期的门禁，不是模型输出验证。

## 验证与证据

- `python -m unittest tests.test_current_v2_sections tests.test_representative_graph_source tests.test_foundry_binary_identity -q`：**15 项通过**，Windows 本地 CPU；包括合成 11-section round-trip、extra buffer/span 的 gap/tail、owner 失效后二次拒绝、版本/身份、缺 kernel/event/generator、错误 ABI/binary/geometry、stale scope、output extent/numel/element size、VMM cursor/events，以及真实 graph 63 结构缺 provider 拒绝。未编译 C++、未 SSH/GPU/模型运行。
- 原始依据：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`、同目录 `qualified-v2-source/{BinaryGraphFormat.h,BinaryGraphIO.cpp,CUDAGraphParallel.cpp,CUDAGraph.cpp,hook.cpp,binding.cpp}` 与 `experiments/results/h20-2026-11-30-s1-single-bucket-oracle/graph_63_FULL_t1_r1_UX_pcN.cugraph`；上阶段 `2026-11-30-s1-graph63-live-bridge/runtime-report.md`。本任务未修改这些材料。
- 契约影响：请主 Agent 将“受限 CPU producer 已实现但 peer 参数、内存节点、allocator events 与 native 单图入口尚无实现”记入状态；后续若以 graph 63 为候选，须先定义 push pack/peer provider 和真实 owner pin，再扩展此 producer 或换后端。输出 `numel/element_size` 由 producer 检查，因为合格 native callback 只读另 7 字段。
- 计划复评：当前结果支持“严格拒绝旧 rank fallback 的 CPU 前置门禁”，对消除完整 capture 依赖的贡献仍是必要但远不充分。建议 Reviewer 独立审查 schema 与 round-trip 后，优先补 Framework 当前资源与 peer push 参数接缝；若 plan/activation/VMM 仍只能来自目标完整 capture，应改方案而非补旧归档。
- 独立核验：尚待本轮 Reviewer；替代解释是伪造的 provider 回执仍可产生 CPU 完整 sections，本测试不认证 native current 字节或模型语义。不存在 GPU 正确性或净收益结论。
- 失败尝试与风险：无重复失败；实现严格拒绝非空 allocator events 和 peer 字段，因此不声称完整 graph 63 功能。`to_binary_for_cpu_test` 的 extra mode 只检查 section 内容，未用代表 parser round-trip；native 读取能力待 C++ 接入验证。
- 资源清理：无 GPU 预约、SSH、后台作业或临时服务器文件；测试临时目录自动清理。
