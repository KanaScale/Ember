# graph 63 当前 rank 参数生成器：CPU 接缝

日期：2026-11-30。状态：**已实现并通过 CPU 验证的受限接缝；未接真实模型当前编译器/activation/attention provider，未做 GPU 验收**。

## 目标与实现

上轮 390 行来源矩阵只指明责任，不生成字节。本轮新增 [`graph63_current_parameters.py`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_current_parameters.py)，接在调用语义配方与现有严格 [`CurrentV2SingleGraph`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/current_v2_sections.py) 之间。它只接受现场 `semantic_source_recipe_only` 形式的节点/调用关联、当前 `BindingScope`、live `ResourceCatalog`、当前 `KernelRegistry` 和由当前编译器持 owner lease 提供的 `CurrentCompiledCall`。离线来源矩阵直接拒绝。

固定源码可确认的指针槽由当前资源生成：embedding 的 input IDs、当前 shard 权重和输出；all-gather 的本地输入、multicast 与 signal 内存；softcap 的 logits 输入和 float32 输出。tensor view 做 dtype、形状、范围和读写检查；通信字节资源做范围与类型检查。其他槽必须由当前编译器/算子适配器提供完整 typed `Argument` 与 scalar 来源。所有槽尺寸按固定 graph 63 ABI 对照，生成的 `Argument` 摘要必须与当前已注册函数 ABI hash 相同；当前 binary SHA256/Foundry CRC64、函数/编译器 lease、scope 一并核对。输出是实际打包字节和可传给 v2 producer 的 `CurrentKernelNode`，`require_live()` 在使用前重读当前资源并拒绝换代。

graph 63 push 继续用专属 `CurrentPushNode`/`PushGroupReady.current_packed(rank,sequence,call_id)`，事件继续用 `CurrentEventNode`；通用参数入口明确拒绝这两类，以免绕开组 Ready 或事件 owner。此接缝最初只覆盖简单算子；本文件后续追加了固定版 RMSNorm ABI 生成和独立的 attention 384B host 打包候选。attention 候选尚未进入 `CurrentCompiledCall`/`CurrentKernelNode`，所以通用参数入口缺完整编译器槽时仍拒绝。

## 验证与限制

`python -m unittest tests.test_graph63_current_parameters tests.test_graph63_missing_calls tests.test_current_v2_sections tests.test_graph63_framework_resources tests.test_graph63_push_resources -q`：29 项通过。新测试用不同 rank 的独立地址生成 embedding 参数，验证 all-gather 当前通信地址与 softcap 当前输出地址，检查离线配方/缺槽/范围/过期 owner/跨 rank 拒绝，并将生成的 embedding `CurrentKernelNode` 送入合成小图严格 v2 producer，核对 11 sections 中的当前指针。`py_compile` 和 `git diff --check` 通过。测试中的编译器 binary/ABI、资源和图均为 CPU fake；不能证明真实 CUDA ABI、图执行或模型正确性。

真实 graph 63 仍缺：代表 rank 的 390 个现场调用 ID；非代表 rank 的 graph activation 张量偏移与存活检查，以及公共 VMM 布局在无 capture startup 的实际映射；当前编译器的 Triton 隐式槽、attention 候选的当前 plan/owner/JIT 接线及 merge 全槽导出；当前 multicast/signal 资源进入同一 guarded catalog；函数 registrar、native builder 和模型输出。当前实现没有读取目标 rank 旧节点归档，也没有在非代表 rank 上 capture，但仍**不能生产可执行全模型图**。

## 2026-11-30 追加：固定 FlashInfer RMSNorm ABI

在 h20 合格环境的 FlashInfer 0.7.4 源码核对 `rmsnorm.py` SHA256 `837a4c785cda9cedf8ee6179a0f98f91af291847fff605188db0c81e9b392d7f` 与 `fused_add_rmsnorm.py` SHA256 `8519f660705e44da4feb5c8d0945fe8ecbc2d19938c6d7f4e98992680e0e0697`。固定 graph 63 的两个调用分别为 16/8/16/8/4 与 16/16/8/8/4 字节：CuTe 2D BF16 tensor 描述符按当前 view 地址和一行长度生成，weight 取当前 rank 权重，`M=1`、`eps` 从当前调用标量按 float32 生成。当前函数 ABI digest、source hash 声明和 owner lease 仍要匹配；旧图参数只作为布局/标量核对 oracle，从未提供当前地址。

`python -m unittest tests.test_graph63_current_parameters tests.test_graph63_missing_calls tests.test_current_v2_sections tests.test_graph63_framework_resources tests.test_graph63_push_resources -q`：30 项通过，其中新增 RMSNorm/fused RMSNorm 使用与旧图不同的当前 rank 地址，核对 16B 描述符、`M`/epsilon、版本不匹配和非有限 epsilon 拒绝。状态仍是**CPU 验证的固定版本 ABI**；真实当前函数/activation/模型 GPU 正确性未验证。上文“CUTLASS norm 描述符缺失”是此前记录，现已由本段的固定 FlashInfer CuTe ABI CPU 实现替代。

复评：简单算子指针槽的当前来源已经能端到端进入 CPU v2 section；继续逐个补常量槽而不取得真实 activation/attention lowering 对实际模型收益贡献很小。下一有界切片应先让 Framework 暴露图内 activation arena 和 attention 当前 ABI/plan 回执，再用合格版本做单 bucket 现场验收。若这两个来源只能通过目标 rank 完整模型 capture 取得，应停跨 rank 图路径，评估其他 Framework/Runtime co-design 优化。上一轮没有为这个 CPU 接缝预约 GPU；本轮另为代表 rank 调用映射采集预约，不能把该采集当模型收益实验。

安装版 FlashInfer 的 `batch_prefill_customize_config.jinja`、`batch_prefill_paged.cuh` 与 `page.cuh` 已取回到[本地源码证据](../../experiments/results/local-2026-11-30-graph63-semantic-recipe)。`PagedParams` 由 `q`、嵌套 `paged_kv_t`、q/output/LSE、`uint_fastdiv`、variant 字段、各 stride、plan workspace 指针和 split-K 元数据组成；`BatchPrefillWithPagedKVCacheRun` 在调用内从当前 TensorView、`PrefillPlanInfo` 与当前 workspace 构造完整 params 后立即 dispatch。**此处是实现当前 384B 包导出的正确接缝**：在相同固定 JIT 特化里复用该构造逻辑导出 typed params/源码身份，并让 Runtime 对当前 owner、plan 和完整 ABI 逐字段验收。Python 侧只替换旧包疑似指针无法证明对齐、fastdiv 或 variant 字段正确。本轮尚未修改 FlashInfer/JIT，也没有 384B 当前包产物。

## 2026-11-30 追加：固定版 384B attention 参数包 CPU 候选

上段记录之后，新增 [`graph63_flashinfer_packet.cuh`](../../experiments/graph63_flashinfer_packet.cuh)、[`graph63_flashinfer_packet.cu`](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/graph63_flashinfer_packet.cu) 和[CPU 检查脚本](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/check_graph63_flashinfer_packet_cpu.py)。输入只接受调用方给出的当前 rank q/KV、indptr、输出、可选 variant 张量、15 项 plan、两个 workspace 的地址与容量，以及 shape/stride/标量；C++ 使用固定 FlashInfer 0.7.4 的 `paged_kv_t` 和 `uint_fastdiv` 构造 384B 包，按源码在 split-K 发射处将 `o/lse/partition_kv` 改为临时结果。无旧归档地址输入，越界 plan offset 被拒绝。版本、specialization、owner 与资源容量必须由未来 Framework 适配器先核验，不能仅凭这个 C ABI 接受外部数字地址。

在 h20 的合格 CUDA 头文件和安装版 FlashInfer 头文件上，host-only nvcc 编译通过；独立 ABI probe 输出 `sizeof(paged_kv_t)=104`、`sizeof(PagedParams)=384`，关键 offset `q=0`、`paged_kv=8`、`o=120`、`lse=128`、`request_indices=304`、`partition_kv=380`。CPU 产物哈希与检查结果（本地材料，未纳入 Git：`experiments/results/local-2026-11-30-graph63-semantic-recipe/flashinfer-packet-host-check.json`）记录普通/拆分 KV、workspace 越界和错误 KV stride 拒绝。旧 graph 63 attention 节点仅用作 ABI/固定标量交叉核对，未作为目标 rank 参数来源。**状态：固定版本 CPU 已验证候选；真实当前 plan/workspace/activation、JIT specialization identity、Graph node 参数接线及模型 GPU 正确性均未验证。**

## 2026-11-30 追加：公共 VMM 布局的 activation 物化接缝

合格 `tp4-direct-template-2026-11-29a` 的四个 `region_layout.json` SHA256 均为 `4643f5709237d30503fbe951173d5c3f51aefcbee9cfde3ef85a1432ac0170b9`，内容完全相同：layout start `61943578624`，final `62688067584`，667 个 live range；捕获循环尾段有 37 个 range、731906048B。Foundry 现有 `preallocate_for_load_mode()` 已调用 `cge.preallocate_ranges(ranges, final)` 建立 VMM 映射。该布局作为[公共证据](../../experiments/results/local-2026-11-30-graph63-semantic-recipe/shared-region-layout.json)保存，**不是目标 rank 完整节点归档**。

新增 [`graph63_activation_layout.py`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_activation_layout.py)：由当前 rank 的 VMM lease/region attestation 持有相同公共布局，要求当前 cursor 精确到 start，调用现有 `preallocate_ranges` 映射剩余 37 段，并在返回前核对 final cursor 和 lease。`resolve(offset, extent)` 只接受捕获循环尾段内连续已映射的 activation 地址；布局哈希、rank、region base/size、范围与 lease 不符均拒绝。两 rank fake mapper 的独立映射、失效 pin、篡改布局、错误 cursor 和空洞范围共 2 项 CPU 测试通过。**这只是可调用的 CPU/Framework 接缝：真实无 capture startup 尚未调用它，未观察 CUDA 映射完成、张量存活或模型输出；映射失败后 worker 必须停用，不能复用部分映射。**

现场采集成功后新增 [`build_graph63_activation_views.py`](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/build_graph63_activation_views.py)，对 129 个 norm 与 64 个 attention 调用逐项比对**同次新图**的参数字节：norm input/residual/weight/output 指针、就地 alias、行数与 epsilon；attention query 和 merge output 指针。权重地址必须匹配同次 `ember-model-resources.json` 中的语义名称，activation 的 shape/stride 实际跨度必须落在公共布局已映射尾段。第二次 SAVE 的四 rank `region_layout.json` SHA256 也均为 `4643f5709237d30503fbe951173d5c3f51aefcbee9cfde3ef85a1432ac0170b9`，与此前合格布局字节相同。生成[193 次调用的代表 rank 偏移清单](../../experiments/results/h20-2026-11-30-graph63-norm-forward/activation-views.json)，SHA256 `fa2ba7b21125eff9a27265f9182b271e4fe49edb890a54844d02cb9dc60addc2`，不携带旧绝对地址作为绑定值。篡改 trace 地址会被图 ABI 核对拒绝；累计相关 CPU 测试 34 项通过。**该清单证明代表 rank 的资源偏移和实测 ABI 相符；目标 rank 映射、当前 tensor owner、attention plan/workspace 和无 capture 模型仍需验收。**

## 2026-11-30 追加：VMM cursor 更正与当前 attention owner

复核合格 Foundry v2 原始 `tests/core/test_allocation_region.py`、`docs/sglang/memory-lifecycle.md` 和 `csrc/hook.cpp` 发现：`preallocate_ranges` 只做 sparse 映射，**不推进 cursor**。先前 fake mapper 自动推进造成了错误的 CPU 通过。现已修正为映射后确认 cursor 仍在 `START_OFFSET`，再由当前 rank 显式调用 `set_current_alloc_offset(FINAL_OFFSET)` 保留整个无 capture 图内地址区间，最后读回核对 cursor 与 lease。合格 v2 的 setter 失败只打印并返回，因此读回不可省略。新增错误 mapper 拒绝测试；**这个修正仍未经过真实 GPU/VMM 验证**。

新增 [`graph63_attention_packet.py`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_attention_packet.py)：从合格偏移文件读取 64 层 query/output offset；从当前 rank 的 VMM arena、首次 plan owner、当前模型层、FlashInfer wrapper、KV、workspace 和 alibi 构造固定 384B 包。固定 FlashInfer 0.7.4 `utils.py` SHA256 `84a5963f7a2fd0b56fe9c7653165f9764f692090253553e31f099be41f2169fb` 的 `_get_cache_alibi_slopes_buf(16, device)` 可在完整模型 capture 外显式准备并同步，owner 持有其当前缓存张量。适配器在打包前后核对 15 项 plan、FA2/NHD/JIT、层标量、张量 storage 地址/容量/shape/stride/device、KV 层和首次 plan lease；固定 host packer 二进制 SHA256 `ec4d822195aa54edeeed5794d81db10816ce4b98b605c0c3ba7f663a48cb6742` 只消费这些当前值。

这是 **CPU 实现及 fake 资源验证**，不是已接正常启动或 GPU 验收。服务器固定 fork 当前文件与本地候选不同，不能覆盖同步；下一实验应在隔离工作树中验证首次 plan、alibi、VMM 与 384B 当前包，再接 `CurrentKernelNode`/真实函数和 native builder。该模块不能单独生产全模型图，也不声明模型收益。
