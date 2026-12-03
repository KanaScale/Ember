# 2026-11-30-s1-graph63-coverage / 独立 Reviewer 结果

- 状态：建议接受 graph 63 的**离线覆盖审计**；当前资源一对一清单、producer、目标 rank 绑定、GPU 正确性和收益均未成立。本报告审 Framework、Runtime、Integration 三份只读报告、oracle 与源码，不修改代码或原始文件。
- 版本：主仓库 HEAD `7d20f76c7e342db1acba2304c2a3660bff3409ce` 加原有大量 dirty/未跟踪成果；固定 SGLang fork HEAD `b8eab207d843333be3a5a6739678dd59fe47e89a` clean，本地 Foundry snapshot HEAD `8ebf121eb0a6503da0d672eb34ba6b295bf3f7a1` clean。服务器实际 reader/overlay、本轮运行时进程未由本审查读取。
- 验证：本地 Python 标准库独立读取三份 rank 0 oracle、S0 inventory，重算 SHA256、节点/边/PDL/trace/资源引用/参数布局和辅助元数据；调用 `read_representative_graph` 解析本地真实二进制。无 SSH/GPU/模型运行。

## 独立复算

三份 oracle 位于 [单 bucket 目录](../../../../experiments/results/h20-2026-11-30-s1-single-bucket-oracle/)；JSON、`.cugraph`、trace SHA256 依次为 `3be433eea725912879f2f27ac34c6803939c8d500983681b0d3fe851d28a0be8`、`24faad855e88b3e85188fcf7e232a05704f156c034b2a0a14d167342110d08ef`、`0e84251dff374577616106aeacf68db019b517ab2ffbf6e5a4b3b8d864d5b33c`。分别与 [S0 binary inventory](../../../../experiments/results/h20-2026-11-30-s0-binding-evidence/binary-topology-inventory.json) 的 rank 0 binary/JSON hash、S0 capture inventory（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/capture-inventory-v2.json`） 的 JSON/trace hash 相同。当前文件是**历史代表 rank 0 capture oracle**；hash 对齐只证明样本来源，不认证目标 rank 当前资源。

独立从二进制 header 读取 v2、flags `0x3e`、1095 nodes、1094 dependencies、1 generator、11 sections、18 strings、0 缺属性；section 1/2/3/4/5/7/8/9 大小为 183960/13128/47304/107524/442040/24/47/188 字节。新 CPU parser 给 1094 kernel + 1 EventRecord、1094 边、834 PDL 边、结构 hash `f34456455c7710dfa16556abefc6541b42f70ab2e066556cf6aacd231ec782e8`。JSON 边为 260 默认、834 PDL；我将 JSON 缺省端口/类型归零后与二进制解析边的五元组集合比较，1094 项完全一致。这只证明 graph 63 结构，不推广到全部 64 图。

trace 共 513 调用、705 唯一节点：257 `aten.mm` 对应 449 节点（192 调用各两节点），QK norm/RoPE/KV store/activation 各 64 节点，剩余 390 节点。剩余符号独立计数为 push 129、fused-add RMSNorm 128、FlashInfer attention 64、merge 64，embedding/RMSNorm/all-gather/softcap 各 1，加 EventRecord 1。graph 63 的 18 个符号对应 17 个历史 binary hash；函数 hash 仍须由**当前** module bytes/ABI 验证。S0 graph 25 是 129 pull，graph 63 是 **129 push、0 pull**，两者不能互作通信验收。

递归遍历 trace 中所有含 `resource/offset` 的 view 得 385 次权重引用且 385 个名字、1346 次 `graph-arena` 引用、143 个不同完整 view、140 个不同 offset。64 个 KV store 的 K/V offset 各有 64 个唯一值、联合 128 个；同一调用 V−K 差值均为 339610112 bytes，扣除这 128 个后旧 arena 还剩 12 个 offset。这些是**旧地址空间中的出现次数和偏移模式**，不能推出 385 个物理根、12 个激活根或当前 rank 的 fused KV 布局。embedding 权重不在 385 个 trace 权重名的语义覆盖内。

旧节点参数布局与 Runtime 表核对一致：257 个 nvjet 含一个无 `value_hex` 的 1720B index 项及 1720B `extra_argBuffer_hex`；192 个 splitK reduce 为 21 项（60B + 20×8B）；QK norm/RoPE/KV store/activation 分别单项 72/72/104/64B；push 单项 80B；fused-add RMSNorm 五项 16/16/8/8/4B；attention 单项 384B；merge 八项 8/8/8/8/8/4/8/4B。旧参数字节、函数 CRC64 和旧地址不能进入新 producer 的目标 rank 值。旧 output section 一项，float32 logits `[1,151936]`、stride `[151936,1]`、numel 151936；allocator `events=[]` 仍含旧 `start_base_addr`，generator 一项（old `id/seed/wholegraph_increment`），EventRecord old id 0/flags 2。我独立解析二进制 section 7/8/9：generator 三个 uint64 与 JSON 相同，allocator/output JSON 与代表 JSON 对象相同。空 allocator event list 不证明当前 VMM cursor 或先前图状态无需处理。

## 发现、版本边界和行动

1. **P2，首图通信门禁尚缺 push-only 组级接缝。** 三份专家报告已正确写明 graph 63 是 push、不能当作 pull table 验收。固定 fork `custom_all_reduce_v2.py:126-146,500-529,550-558` 对 one-shot push 返回 `use_graph=False`，不会分配 graph row；capture 后 pending 为空时原生 `_register_graph_inputs` 返回。现有 `ember/group_registration.py:_inspect` 明确要求至少一个 pull，不能拿其四 rank receipt/peer-table Ready 给 graph 63 背书。可复用 `CollectiveBinding.prepare/pack` 的 push-only 本地资源与 80B ABI 检查，但仍需当前 communicator 的 peer push slots/epoch/owner、跨 rank 相同序列的 coordinator/transport 与关闭时序；不得伪造 pull 回执。graph 25 才是 pull table 的独立门槛。
2. **P2，实际当前来源覆盖仍是设计门槛。** Framework 报告明确 385+1 权重候选、64 K/V 对、静态 decode buffers、attention wrapper/plan、output/activation/VMM、generator/event 尚无固定模型当前 accessor/owner/ABI 的逐节点矩阵；Runtime 报告明确 390 未覆盖节点和全部 1094 kernel 参数/函数身份尚缺。新 CPU `CurrentTensorResources` 与 `RepresentativeGraphStructure` 不能把旧样本的 705/1095 节点覆盖升级为全图当前绑定。最小反例是 attention 384B 参数、旧 VMM `start_base_addr` 或 output `data_ptr` 只能从代表/目标 archive 拿到时，严格 producer 应失败；若目标非代表 rank 打开自身完整节点归档兜底，直接违反任务门槛。
3. **P2，v2/v3 构建不能混用。** 合格 v2 构建只读记录（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）载明历史 `foundry-operator-runtime-20261130b` header `FORMAT_VERSION=2, MIN_SUPPORTED_VERSION=1`、ops.so SHA256 `49df293a…0443310`，后者与 S0 `operator-provenance.json` 完整 hash 相同；该记录是主 Agent 远端只读取证，本审查仅复核落盘身份关系，**未逐文件核对其 reader/overlay**。本地 clean `foundry-main-fixed/include/BinaryGraphFormat.h:39-43,245-253` 明确 v3 only、48B generator（placement/seed_ptr/offset_ptr），而 `direct-template-source/BinaryGraphFormat.h:40-41,244-249` 为 v2、24B generator。首候选应固定历史合格 v2 并实核 reader/overlay ABI；若升级 v3，重新定义 RNG buffer placement/跨图 VMM 顺序和 producer/reader，不从 v2 seed/空 allocator events 猜新字段。源码更新或 clean 状态均非模型验证。

**Integration 报告复核**：[integration-report.md](integration-report.md) 修订后正确写 `allocator_events.events=0`、`output_tensors.tensors=1`。我独立按 `<QQII6QI4x` 解出 129 个旧 push 参数，全部 80B、rank 0、`num_vecs=640`（BF16 16B vector → 10240B）、同一旧 slots/epoch/multicast/stride，旧 `slot_bytes=917504`，输入地址 3 种、输出 2 种、历史 binary hash 单一 `12822575677175411466`，与报告一致。`custom_all_reduce.cuh:61-67` 的 `AllReducePushParams` 和 `communicator.cuh:128-133` 的 `PushWorkSpace` 不含 pull table；push-only `CollectiveBinding` 可本地准备但不能替代组协调或真实 push kernel 同步。报告将所有旧值标为 oracle，未当当前 provider。

未发现三份报告把旧 rank 0 地址/参数称为当前 provider、把 graph 63 称为 pull、或把静态源码称为 GPU 输出。上述 P2 是下一阶段未闭合的接口/证据门槛，并非本次只读审计代码回归。与前轮 Reviewer 的 O(R×Q) 当前 tensor 检查和 O(R²) 根区间检查风险一致，真实启动收益仍须包括这些成本。

**可证伪下一步**：在同一当前 rank、固定 graph 63，先导出 1095 node ID 的完整 provider/ABI 来源矩阵；当前 model/KV/runner/FlashInfer/communicator/VMM/RNG/output 给出 owner/generation、初始化点、参数字段及 module CRC64/SHA256 对应。CPU producer 对任一缺项、旧地址/旧参数 fallback、错误 function/属性/PDL 明确拒绝；建立 push-only 当前组 Ready。随后主 Agent 核对合格 v2 reader/overlay，独立观察非代表 rank 不做 full capture、不打开自身节点归档，GPU 预约后只先测单图输出，再扩 graph 25 pull、64 shapes 与端到端同机并行墙钟。若 attention plan、VMM 或输出 ABI 仍只能从目标 rank full capture/自身归档取值，停止本接缝，转显式 Framework provider 或受控局部 lowering；同假设两次无新信息失败即停。

独立核验限制：本地只读 CPU 与源码审计；没有远端进程观测、新构建、CUDA 图、模型输出或性能。资源清理：未创建预约/作业/外部临时文件。
