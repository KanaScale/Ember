# graph 63 显式准备接线：CPU 实现记录

日期：2026-11-30。GPU 实验仍按用户暂停要求未运行。本轮直接推进 Framework owner、首次 attention plan、当前 rank 函数、push 通信与 native 接口；以下状态严格限于代码和 CPU 证据。

## 版本与来源

- SGLang 本地固定 fork HEAD `b8eab207d843333be3a5a6739678dd59fe47e89a`，本轮前 `model_runner.py`、`cuda_graph_setup.py`、`decode_cuda_graph_runner.py` 已有 static opt-in dirty 改动。本轮在该工作副本叠加首次 plan 候选和[显式准备补丁](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/overlays/graph63-explicit-prep/README.md)，保留历史 `results/` 快照。
- 首次 plan 候选来源 `experiments/results/h20-2026-11-30-s1-first-plan-cpu-provider/first-plan-candidate.patch`，SHA256 `2d9ad82a7fd5cd0e7b0f50593f8a94eac7e1eeebd8c2e9c4fde83c63dbcd7a53`。本轮三个补丁 SHA256 依次为 `301ec4857ee603a4ac55c7b9478bfc4174dfcbbfe3698f7a771228f5976c41af`、`f21cbeb63afcceba94c9245097de0d2219ac215969d96f90bb4bac389ef0d432`、`935e23959cb0c61f8a04ecb8b31cee2c9bae4f1efd0452d0e3f1055d8b214fb9a`。
- 合格 Foundry v2 构建仍固定 `foundry-operator-runtime-20261130b`、so SHA256 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310`。本轮只读 h20 合格 build 的 `csrc/include` 16 个文件到本地独立 `experiments/runs/foundry-v2-current-candidate/`；`hook.cpp`、`CUDAGraphParallel.cpp`、`BinaryGraphFormat.h` 的 SHA256 分别与历史证据 `29300c4c…`、`cfdf90f3…`、`ce44b14b…` 一致。本轮未改合格服务器构建、未调用 GPU。

## 已接代码与缺口

| 项目 | 本轮实际改动 | 尚未闭环 |
| --- | --- | --- |
| Framework owner | [一次性 owner manager](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_first_plan_owner.py)持静态 model/pool/buffers/backend 与 workspace 快照，检查 scope/epoch、当前配置、请求门禁并在首次 plan 窗口拒绝走 `before_mutation` 的写入；成功 lease 可被 tensor 目录消费 | 固定 fork 的所有结构性 mutator 尚未统一接 gate；不是 graph/replay/output 全生命周期租约 |
| FlashInfer 首次 plan | opt-in 专属 workspace 在任何 warmup 前 `torch.zeros`、记录并同步完成事件；候选 probe 核当前 receipt、在 owner 窗口调用首次 plan 和 fast replan；`ModelRunner.prepare_graph63_first_plan` 暴露显式调用 | 尚未在正常 startup 调用；设备执行、排他、FlashInfer 真实 plan 及失败后 worker 停用未 GPU 验证。返回 `graph_ready=False` 诊断 |
| rank 专属函数 | [当前 CUDA module provider](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/cuda_module_provider.py)从调用方当前 binary bytes 核本 rank SHA256，检查 CUcontext/device，加载 module、按 symbol 取函数，交 `KernelRegistry` 持有并支持失败回滚重试；接口依据 [NVIDIA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MODULE.html) | 未从真实 SGLang 当前 compiler 取得 1,095 节点函数，也未接 Foundry 当前函数 registrar；不支持 `CUlibrary`/NVSHMEM 特殊装载 |
| graph 63 push 通信 | 固定 fork symmetric workspace 在零化和 TP barrier 后发布 finalize 对象回执；[当前 push adapter](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_push_resources.py)读取四 peer slot、epoch、phase、owner、空 pull 表，交给既有 `PushGroupReady` 的输入契约 | 未做实际 GPU peer 读回和跨进程 Ready；Framework `no_active_work` 与完整通信 close gate 尚需接入。graph 63 的 push 不产生 pull 注册行 |
| native 图构建 | 只读核合格 v2 完整源码；现有 C++ host [严格内存预检](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/current_v2_native_host_preflight.cpp)仍可消费 11 sections | **没有实现 native 构图入口。** 旧函数查询缺项 `abort()`，不能接新 producer；目标 rank 1,095 节点当前 ABI/参数尚未覆盖，不能伪造可执行图 |

## CPU 验收与复评

三个 fork patch 在历史候选源码上顺序应用并通过四文件 Python 编译；同样已应用于本地固定 fork，嵌套 fork `git diff --check` 与改动 Python 文件编译通过。`python -m unittest tests.test_graph63_first_plan_owner tests.test_graph63_first_plan_provider tests.test_cuda_module_provider tests.test_graph63_push_resources tests.test_graph63_framework_resources tests.test_current_v2_sections tests.test_push_group_ready tests.test_current_v2_native_host_preflight -q`：72 项通过。测试模拟当前 CUDA driver、workspace 与 owner；**不是** GPU 或模型正确性。服务器只读 SSH 访问用于核对源码，不曾启动服务、GPU 作业或预约。

本轮复评：显式准备已从单纯 tensor 接缝推进到真实 fork 的 workspace/首次 plan 与通信 finalize 时序，并有当前 module loader；继续构图的关键路径是当前逐节点 ABI 来源、Foundry 可恢复函数 registrar 与 native builder。当前 390 个节点没有语义映射、全部 1,095 节点缺完整目标 rank 当前绑定；在此之前添加可返回“Ready”的空壳会掩盖目标缺口。完成门槛仍是非代表 rank 免完整 capture/自身节点归档、全模型正确输出和同机净收益。
