# 2026-11-30-s1-graph63-coverage / Runtime 结果

- 状态：graph 63 的本地离线结构/调用覆盖审计完成；没有新 producer、当前目标 rank 绑定或模型执行。
- 结论：代表 rank 0 的 v2 `.cugraph` 是合格的**结构 oracle**（1095 节点、1094 条完整边、834 条 PDL 边），但旧调用 trace 仅给 705 节点语义线索，390 节点连该线索都缺；**全部 1095 节点**仍待当前目标 rank 的真实参数/函数 provider。服务器历史合格 `foundry-operator-runtime-20261130b` 已只读核对为 v2，可固定作首候选；本地另一个 clean `foundry-main-fixed` 是 **v3 only**，不能混用两者的 RNG/reader ABI。
- 改动：仅新增本报告；未改代码、canonical 文档或旧 oracle。
- 验证：本地 Python 标准库只读 JSON/二进制与 `read_representative_graph` 解析、SHA256/计数对照；固定 C++ 源码与 git 身份核查。无 SSH、GPU、C++ 编译或模型验证。
- 证据：[代表 JSON](../../../../experiments/results/h20-2026-11-30-s1-single-bucket-oracle/graph_63_FULL_t1_r1_UX_pcN.json)、[代表二进制](../../../../experiments/results/h20-2026-11-30-s1-single-bucket-oracle/graph_63_FULL_t1_r1_UX_pcN.cugraph)、[调用 trace](../../../../experiments/results/h20-2026-11-30-s1-single-bucket-oracle/ember-gemm-calls-63.json)；与 [S0 二进制清点](../../../../experiments/results/h20-2026-11-30-s0-binding-evidence/binary-topology-inventory.json) rank 0 graph 63 的 hash/边数吻合。合格 v2 构建身份（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）由主 Agent 只读取回。
- 契约影响：首候选固定合格 v2 build 并核对 reader 的真实 ABI/overlay；若将来迁至 v3，明确定义当前 RNG `placement/seed_ptr/offset_ptr` 与跨图 VMM 顺序并同步新 producer/reader。CPU `ProgramTemplate`/`.ert` v2 不可冒充 v3 LOAD。
- 计划复评：graph 63 没有 pull table，适合先关单图正确性，但仍有 129 个 push 节点及 1 个 all-gather；随后用 graph 25（batch 39，129 pull）验证 table 路径。若 attention plan、VMM 或输出 ABI 仍只能靠目标 rank full capture/节点归档取得，按停止条件改显式 provider/局部 lowering，不复制旧值反复试探。
- 独立核验：需要 Reviewer 对照三份原始 oracle、v2/v3 C++ ABI、合格服务器构建来源与目标 rank provider；本报告不证明真实模块、资源或收益。
- 风险、失败尝试与已排除原因：未做失败实验。旧 rank 0 地址、CRC64、函数名和参数字节均未作为目标 rank 值；本地清洁的 `foundry-main-fixed` HEAD `8ebf121eb0a6503da0d672eb34ba6b295bf3f7a1` 不等于合格 v2 build，不能因其更新就自动升级。
- 未完成 / 下一步：主 Agent 汇总 Framework 资源报告后固定 graph 63 的逐节点来源矩阵；Runtime 后续实现仅在新 ABI/当前 provider 齐备时进入 CPU producer/reader 门禁。
- 资源清理：未创建进程、GPU 预约或外部资源，不适用。

## 版本与结构事实

三份本地 oracle SHA256 分别为 JSON `3be433eea725912879f2f27ac34c6803939c8d500983681b0d3fe851d28a0be8`、二进制 `24faad855e88b3e85188fcf7e232a05704f156c034b2a0a14d167342110d08ef`、trace `0e84251dff374577616106aeacf68db019b517ab2ffbf6e5a4b3b8d864d5b33c`。二进制 header：v2、flags `0x3e`（含完整属性）、1095 nodes、1094 dependencies、1 generator、11 sections、18 strings、0 个缺属性节点；section 1/2/3/4/5/7/8/9 分别为 183960/13128/47304/107524/442040/24/47/188 字节。代表结构 parser 得到 `structural_sha256=f34456455c7710dfa16556abefc6541b42f70ab2e066556cf6aacd231ec782e8`。JSON 边有 260 条默认 `(0,0,0)`、834 条 `(1,0,1)` PDL；二进制读取边数与 S0 inventory 一致。节点 ID 恰为 0–1094，但新 producer 必须按显式 ID/边验证，不能从此样本的顺序推导一般契约。

`ember/representative_graph_source.py:53-87,90-229` 保留 node ID/type、1094 条 v2 边及端口/类型、kernel launch、函数属性、节点扩展属性、公共属性和无旧绑定值的结构 hash。它**有意不保留**旧函数符号/CRC64、参数/extra buffer、output/allocator/generator JSON、event ID/flags；`source_sha256` 只追踪含旧 rank 0 值的原件，不能用作跨 rank 公共结构身份。graph 63 实际只有 1094 kernel + 1 EventRecord（ID 0，旧 flags 2），没有 memset/memcpy/event-wait；无内存节点不消除运行时暂存、VMM 或输出责任。

版本反证：主 Agent 的 只读构建核对（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）确认服务器历史合格 `foundry-operator-runtime-20261130b` 的 `FORMAT_VERSION=2, MIN_SUPPORTED_VERSION=1`，header SHA256 `ce44b14b...`、ops.so SHA256 `49df293a...` 与 S0 provenance 相同；同一构建的 `csrc/hook.cpp:535-541` 独立核对为 Boost CRC64/XZ 参数 `0x42F0E1EBA9EA3693`、init/xor 全 1、reflect true。可把该**具体构建**作首候选；仍需核对其 reader/overlay 源与新 producer ABI，不可仅凭 v2 数字推断 `direct-template-source` 完全相同。后者的 `BinaryGraphFormat.h:38-43,244-249` 接受 v2、`BinGenerator` 为 24B。另一个本地 clean `foundry-main-fixed/include/BinaryGraphFormat.h:39-43,245-253` 是 v3 only、48B generator，新增 `placement,seed_ptr,offset_ptr`；其 `csrc/BinaryGraphIO.cpp:318-325,354,368` 按新布局写入，`csrc/CUDAGraphParallel.cpp:2306-2320,2950-2967` 解析字段、`register_native_rng` 后 replay allocator 并 `verify_native_rng`。`csrc/CUDAGraph.cpp:65-100` 要求 `RngPlacement::Recorded` 且种子/offset 指针处于已 replay 的 allocation；`:1350-1367` 说明该 allocation 可来自**先前图的 record window**。graph 63 旧 v2 generator 只有 `id/seed/wholegraph_increment`，本图 allocator `events=[]` 但 `start_base_addr` 非零；若将来升级 v3，这些字段不能推断新 RNG buffer/跨图 VMM 状态。即便先用 v2，空 event list 也不能证明当前 VMM cursor 与输入资源已齐。

## 逐类覆盖：旧 capture 只作差距 oracle

trace 有 513 次调用，指向 705 个**唯一**节点（257 次 `aten.mm`→449 节点；qknorm、rope、store-cache、activation 各 64 次/64 节点）。这是旧 capture 中的语义线索，**不是** 705 节点已有真实当前 provider。这些调用的旧 `actual_addresses` 不能作为当前目标 rank 值；当前 `gemm_calls.py`/`binding_pipeline.py` 的配方路径只证明 CPU 合同，尚无 graph 63 全部真实 provider。

| 节点类 | graph 63 数量与旧参数形状 | 新目标 rank 当前来源 / 未闭合事项 |
| --- | --- | --- |
| GEMM | 449：257 个 nvjet GEMM 采用 1720B extra buffer（JSON 同时有空的 1 个 `kernelParams` 项）；192 个 cublasLt splitK reduce 为 21 参数（60B + 20×8B）。涉及 5 个 nvjet 形状符号和 1 个 reduce 符号。 | 257 次语义调用的 tensor/stride/shape、当前权重/activation storage、tactic/编译身份、1720B ABI 完整声明；192 个 reduce 参数需独立 typed ABI 与 workspace，不能以旧 extra/参数 byte 直接覆盖。当前只有调用 trace 旧值与部分 CPU recipe；真实 loader/allocator 未接。 |
| qknorm / rope / store KV / activation | 各 64，旧单参数 struct 分别 72/72/104/64B；共 256。 | 当前算子配方与当前 Q/K、KV pool、position/slot metadata、activation 地址及别名；Framework provider 要在 graph/attention 状态完成后证明 owner/generation 和全字段 ABI。旧 trace 是 oracle。 |
| TP4 push | 129，旧单参数 80B，1 个 push 函数 hash；**无 pull 节点**。 | `CollectiveBinding.pack` 的 `<QQII6QI4x` 是 CPU ABI 候选（`ember/collective_binding.py:279-293`），必须从当前 communicator、peer push slots/epoch、input/output view 注册并证明 native 可见性及整组失败清理。无 pull 只减少本图 table 变量，不豁免通信注册。 |
| fused-add RMSNorm / RMSNorm | 128 + 1；旧五参数大小 16/16/8/8/4B 与 16/8/16/8/4B。 | 当前 FlashInfer/CUTLASS wrapper 的 typed 参数、权重/残差 alias、function variant/几何；未见完整当前 provider，旧 binary bytes 仅供 ABI 对照。 |
| FlashInfer attention / merge | 64 + 64；attention 旧单个 384B 参数，merge 旧 8 参数大小 8/8/8/8/8/4/8/4B。 | 当前 plan 输出、host/device metadata、KV indices/indptr、workspace 与 wrapper 实例/库身份、merge 临时区及 lifetime；现有 tensor catalog 不覆盖全部，不能扫 384B 疑似指针。 |
| embedding / all-gather / softcap | 各 1；旧参数个数 5/6/7，元素宽度见原 JSON。 | 目标 rank 当前编译函数、embedding shard、通信 handle、logit/output view 与 ABI；S0 证据指出 embedding 与 all-gather 跨 rank hash 不同。graph 63 的 18 个符号只对应 17 个旧 hash（attention/merge 共享一 binary），必须以当前 binary bytes 的 CRC64/SHA256、symbol、ABI 校验，不能按符号数推断 module 数。 |
| EventRecord | 1（旧 event ID 0、flags 2）。 | 本地图创建并持有 CUevent，按正确 flags/边连接，在 graph/exec drain 后销毁；旧 event ID 只是代表 archive 内映射。 |

上表后五行合计 390 个旧 trace 未覆盖节点：129 push + 128 fused-add + 64 attention + 64 merge + embedding/RMSNorm/all-gather/softcap 各 1 + EventRecord 1。旧 `.cugraph` 的 47304B param index 即 5913 条参数索引，另有 442040B extra 数据；这不是当前 ABI 已验证的证据。`direct-template-source/BinaryGraphFormat.h:116-174,259-272` 与 `CUDAGraphParallel.cpp:1464-1580,1838-1889` 要求 function hash/name、参数布局、几何/函数与节点属性和完整 PDL 边同时匹配。合格服务器 v2 的 CRC64 算法由上引只读证据确认；**本地 v3** `foundry-main-fixed/csrc/hook.cpp:921,1026,1666,1750,4613-4650` 展示当前 bytes 求 hash、登记并以 `(hash,symbol)` 查函数的机制，不能未经核对把该 v3 实现细节全归给 v2 实际 build。v3 查询缺失会 abort，真实 v2 producer 也应先确认其对应错误路径并作可恢复的身份/ABI 门禁。

## 辅助元数据与最小生产接缝

旧输出 section 为 `{type:1,tensors:[...]}` 一项；该 tensor 的 `sizes=[1,151936]`、`strides=[151936,1]`、`dtype=6`、`device_type=1`、`device_index=0`、`numel=151936`、`element_size=4`、`requires_grad=false`，旧 `data_ptr` 不得复用。本地 v3 `foundry-main-fixed/csrc/CUDAGraph.cpp:1263-1342` 展示用 AOTI 获取/重建这些字段、从 blob 无 deleter 的机制；首候选 v2 必须核对其对应重建接口，且当前 tensor/underlying storage 必须活到最后 replay。旧 allocator section 有 `start_base_addr` 和空 `events`；当前 VMM pool、cursor 与先前图映射责任依然存在。旧 generator 一项（id 0、wholegraph_increment 0）只能说明代表 v2 archive 形状，不能给目标 rank 种子或 v3 placement/指针。

**候选 producer/reader 合同（尚未实现）**：首候选固定上述合格 v2 build。输入 `RepresentativeGraphStructure` 的完整节点/PDL/属性及结构 hash；每 node ID 的当前 rank `BindingScope`、function lease（同份当前 binary 验 CRC64/SHA256/symbol/ABI）、exact kernel argument schema 与字节、launch/属性匹配；本图当前 event；当前 output tensor 与 Foundry dtype/device enum；当前 VMM/allocator cursor 和 v2 generator state/注册时序；当前 TP4 push communicator 与 attention plan/workspace lease。输出只能是新**明确版本**的 rank-local graph build 输入/owner，再在 C++ 当前 context 创建 CUgraph/exec。可参照已固定 v2 `direct-template-source/CUDAGraphParallel.cpp:2235-3022` 的 graph shell、on-demand 参数准备、节点/PDL add、generator→allocator→output 顺序，但须先核实合格构建 ABI；现有 `read_binary_graph_file` 路径以 archive section 4/5/7/8/9 为输入，旧 `.ert` patch 仍复制 rank 旧值。若选 v3，则增加 placement/recorded buffers 并单独升级/验证；两者均需新 producer/reader 或直接本地参数接口，不得把旧 archive 参数复制到新 section 后宣称免 capture。

**最小 CPU 缺项门禁**：逐 node ID 对账 1095 个且 node type、1094 条边/834 条 PDL 的结构 hash 精确匹配；1094 kernel 均有当前函数及不歧义的 ABI/schema、完整参数覆盖（包含 257 extra buffer 和 192 splitK reduce）、几何/属性可支持；128 fused-add、64 attention、64 merge、129 push、4 个单点 kernel 与 EventRecord 均有 provider；所有 view 检查 storage owner/generation/dtype/strided extent/alias，attention plan/workspace 与 VMM 映射范围受当前 owner 持有；输出字段完整且当前地址 live；合格 v2 generator/allocator 注册与依赖顺序完整（若改 v3 另验 placement/recorded buffers）；TP4 group/communicator 当前并 Ready。任何未知参数字节、函数变体、属性、缺图、缺 metadata 或 fallback 均拒绝。CPU 通过之后才考虑 GPU 单图正确性；graph 25 的 pull table、全模型多 bucket/非代表 rank 无 capture 与并行墙钟仍各有独立门槛。

**停止条件与反证**：合格 v2 首候选已找到，但本地 v3 loader 不读 v2 oracle，不能无验证迁移；graph 63 空 allocator event 无法证明 RNG/VMM 已准备；trace 705/1095 无法生成完整图；output blob 与 attention plan 的当前来源未接；push 仍需要原生通信可见性。若这些字段只能从目标 rank 旧完整 capture/节点归档提取，停止以该路径生产并由主 Agent 协调显式 Framework/Runtime 接口或限定局部 lowering。无 GPU/性能结论。
