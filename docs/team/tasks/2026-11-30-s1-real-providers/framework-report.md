# 2026-11-30-s1-real-providers / Framework 首轮审计

- 状态：完成首轮源码审计与 S1 切片 A 的 CPU 实现；真实 PyTorch/CUDA provider 尚未验收，CUDA 行为未验证。
- 适用范围：本地固定 fork `experiments/runs/sglang-foundry-dep-b8eab` 与 `experiments/runs/foundry-main-fixed` 的现有工作树；没有把 HEAD 或当前 CPU fixture 当作生产能力。

## 当前资源的实际来源与顺序

1. `model_runner.py:743-792` 先 `load_model()`，然后 MoE/后加载变换、KV dtype 与 megakernel 准备。`load_model():1409-1441` 在 `loaded.model`、平台后处理和预编译后返回。权重目录应在所有会替换参数/存储的后加载变换完成后，从当前 `self.model.named_parameters()` 及必要 buffers 枚举，不能在刚赋值 `self.model` 时冻结地址。还需识别共享 storage、tensor 的 shape/dtype/stride/storage_offset、设备和是否被 offloader/LoRA/后续切换替换；仅名字不足以证明生命周期。
2. `model_runner.py:1021-1057` 的 `alloc_memory_pool` 明确只创建 KV/请求池，不创建 backend 或 graph；`kv_cache_configurator.py:582-621` 解析容量并初始化池。`memory_pool.py:404-426` 的 `ReqToTokenPool.req_to_token` 是 `[size+1,max_context_len]` 的 int32 零初始化张量，首行供 padded graph 请求使用。MHA KV 在 `memory_pool.py:2666-2677,2679-2758` 按 NHD/HND/其他布局创建；通常逐层 K/V，`2750-2755` 在 K/V 同形时二者是同一 `fused` storage 的两个 view，不能登记为重叠的独立根；`2756-2758` 又有独立分配分支。以运行时实际 tensor storage 身份和 offset 声明根/alias，禁止由模型几何猜测。
3. `model_runner.py:1164-1183` 在 KV 池之后创建 attention backend。固定 FlashInfer backend 的 `flashinfer_backend.py:497-548` 分配共享或独立 uint8 workspace、逐 wrapper `kv_indptr` 和 `kv_last_page_len`，并依赖 `req_to_token_pool.size`。decode graph runner `decode_cuda_graph_runner.py:493-499` 调用 backend `init_cuda_graph_state`；`flashinfer_backend.py:1240-1293` 再分配 graph KV indices、SWA target、prefill mask/indptr。`1295-1325,1468-1514` 的 wrapper 按 batch/模式惰性创建；full-CG prefill 的专用 workspace/indptr/indices 在 `1359-1466` 按设备 SM 数和最大 bucket 计算，并在 wrapper 创建时分配。必须先固定 shape/算法族并显式触发/声明这些资源，且 `plan()` 的 workspace 与内部状态需逐调用证明，不可视为普通静态指针。
4. 当前 Foundry VMM **仍是旧 SAVE 的布局回放**：`hooks.py:397-413` 设布局起点、LOAD 首次 graph restore 前预分配；`runtime.py:348-369` 的 SAVE `region_layout.json` 记录 watermark/live ranges，`runtime.py:418-453` LOAD 读取并映射这些范围。`hooks.py:421-473` 表明 SAVE 对每 shape 执行模型 `forward_fn` capture，LOAD 复跑上游 capture loop 的 eager 部分并读取已归档图，虽不运行 forward。故当前 LOAD 无 forward 不能证明非代表 rank 无自己的完整 SAVE/布局归档依赖；旧 VMM layout 尚无声明式替代。

## 可执行的最小切片与契约

- 在模型后加载变换完成、KV pool 与 backend 初始化之后，增加固定 Qwen3 BF16 TP4/指定 decode bucket 的**只登记已有资源** provider：从当前权重、`req_to_token`、各层 KV 和 FlashInfer 已物化静态张量构造 `StorageSpec`；根以 `tensor.untyped_storage().data_ptr()/nbytes()`、alias 以 `storage_offset()*element_size()`，同时记录 tensor shape/dtype/stride 和 owner lease。`ResourceCatalog.materialize` 的 provider `allocate/initialize/release` 见 `ember/resource_manifest.py:118-131,166-223`；`external` lease 释放只解除 catalog 引用，模型和池负责实际存活。调用方每次重建分配新 `BindingScope.generation`，在 graph drain/destroy 后关闭 catalog。拒绝不在单一 scope、容量/别名不符、tensor 换代和不受支持布局。
- **不要直接把这个切片宣布为全模型物化**：graph 内激活/临时空间、FlashInfer plan 的内部 buffer/host metadata、完整 prefill/多 bucket、输出别名、allocator/generator 和 VMM 地址布局尚无无 capture 生产者。下一步优先做单 bucket 的资源清单与实际 tensor 地址/alias 对账，并把 plan 的可声明输入、确定性输出和库版本身份列成 provider 合约；随后才做非代表 rank 无旧归档的完整绑定候选。若 plan 或激活布局只能由该 rank 完整 forward/capture 得到，按任务停止条件停此接缝，改显式资源或受控局部 lowering 方案。

## 验证、独立核验与资源

- 验证：本地 `rg` 与带行号源码读取；未运行 Python/CPU/GPU/SSH，未导入 torch/FlashInfer，也没有模型或性能结论。建议 Reviewer 交叉核对实际固定 Qwen3 路径的 KV pool 分支、权重共享 storage、FlashInfer plan 内部 allocator 和 Foundry VMM 顺序；其他布局分支不能从 MHA 常规路径外推。
- 契约影响：主 Agent 应增加 `CurrentTensorLease`/view 元数据及 owner、初始化完成点、代次失效、layout/alias 校验和 attention plan 输出清单；旧 `region_layout.json` 只能作为隔离 oracle，不能由新 provider fallback 读取。
- 资源清理：未创建进程、预约或临时文件；只写本报告。

## S1 切片 A 实现与验收（本轮追加）

- 改动：新增 `ember/current_tensor_resources.py`。`TensorSource(name, get_tensor, alias_of)` 要求调用方从当前 model/pool 字段提供 accessor；`CurrentTensorResources` 采集实际 tensor 的 untyped storage `_cdata`、基址、容量、当前数据地址、storage offset、shape/dtype/stride/device；仅接受 bfloat16/float32/int32/int64/uint8、1–4 维正 shape/stride 和明确的 CPU 测试设备或 `cuda:<scope.device>`。根登记整块 storage，显式 alias 绑定同一 storage 身份并登记实际 view span；不同根重叠由 `ResourceCatalog` 拒绝。Reviewer 发现将裸 `.catalog` 传入现有 pipeline 会绕过原适配器校验；已改为 `_CurrentResourceCatalog` 子类，在 `require_live` 中重新核对 accessor，继承的 `resource`/`resolve` 因此同样拒绝换代，并在子类 `resolve` 约束已声明 view 区间。检查函数不调用 catalog，避免递归；`close`/失败回滚仍走基类 lease 清理。
- 验证：新增 `tests/test_current_tensor_resources.py`，CPU fake 覆盖融合 K/V 根与两个 alias、当前 tensor/原位 storage 换代、generation 错误、越界/指针/设备/dtype/stride 错误、未声明重叠、回滚释放及 CPU 设备显式声明；追加裸 `.catalog.require_live/resource/resolve` 换代拒绝、直接 catalog view 越界拒绝及换代后 close。Python 3.13.2 下 `python -m compileall -q ember/current_tensor_resources.py tests/test_current_tensor_resources.py` 通过；`python -m unittest tests.test_current_tensor_resources tests.test_resource_manifest -q`：24 项通过。环境无 pytest；本地 `importlib.util.find_spec('torch')` 为 `None`，未运行真实 torch smoke；没有 SSH/GPU/模型结果。
- 失败边界：适配器要求 `untyped_storage()._cdata` 作为当前 storage identity；缺失即拒绝。该字段为 PyTorch 私有接口，固定 fork/远端实际 torch 版本的行为需独立核对；只有地址相同不能证明 storage 未换代。Accessor 必须真正回读模型/池的当前字段，若调用方闭包永远返回旧 tensor，本模块无法发现模型外部字段已替换。CPU 检查不能证明 GPU 数据初始化、异步写入完成、allocator/VMM 映射或 FlashInfer plan 正确。
- 计划复评：切片 A 的可证伪接口和 CPU 负例成立，支持继续对固定 Qwen3 路径做真实 tensor smoke 与资源目录清点；若远端当前 torch 不提供可核对 storage token，先调整身份接口，不放宽为裸地址比较。切片 A 不解除旧 `region_layout.json`、完整 forward/capture 与实际模型收益缺口。
- 独立核验：尚待 Reviewer 核对 API/失败边界与 CPU 负例；Foundry/GPU 资源生命周期由主 Agent 集成后另验。
- 资源清理：未创建进程、预约或临时文件；本轮仅新增分配的模块、测试并更新本报告。
