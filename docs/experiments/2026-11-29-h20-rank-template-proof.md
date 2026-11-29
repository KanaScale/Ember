# 跨 rank Graph Template：语义绑定原型与双 GPU 验收

日期：2026-11-29。开发分支：`feature/cross-rank-graph-template`，未合并 main。

## 已实现的结果

同一份无进程地址的 GraphTemplate，可以由两个 rank 使用各自的新资源与当前 IPC 映射生成本地 CUDA Graph。两轮独立进程启动、每轮双 rank、每 rank 三组输入，共 **3,072 个 float 输出**与算术参考逐元素完全一致。

这是一个可执行的架构机制原型：**声明模板 → 创建资源 → 交换当前句柄 → 语义绑定 → 本地实例化 → 全组 Ready → replay → 组内完成后释放**。程序直接创建节点，没有调用 capture API，也没有读取 per-rank Graph 节点归档。它不是之前的 JSON 差分压缩工具。

本轮是已知 ABI 的 peer sum + rank-local scale 小算例，使用 CUDA Driver 验证接口。**尚未接入 Foundry 的模型恢复路径，不代表 SGLang TP2/TP4 整模型已支持跨 rank Template，也不提供启动或吞吐加速结论。**

## 核心实现

[`ember/graph_template.py`](../../ember/graph_template.py)只依赖标准库，不导入 CUDA/Torch：

| 接口 | 当前作用 |
| --- | --- |
| `GraphTemplate` | 持久化公共节点、完整边/端口/类型、launch 属性、参数 ABI、各 rank 允许的内核变体，以及兼容性身份；内容哈希覆盖这些字段 |
| `RankBinding` / `Resource` | 关联当前 rank、group、资源 generation；提供逻辑资源的地址、范围、所有者，标量及实际内核身份 |
| `bind()` | 按声明 ABI 生成参数字节，支持结构体中的资源字段、标量、常量和显式 padding；拒绝未声明/opaque 字节，不按保存数值猜测指针 |
| `DistributedGraphPlan` | 检查所有 rank 恰好到齐、模板和通信顺序一致、group/generation 与节点/边一致；协调者在本地实例化成功后才开放执行 |

模板使用单独的格式版本和内容身份，反序列化后重新验证。指针字段必须明确资源范围，不能越界；绑定会拒绝错误 owner、旧 generation、错误内核 binary/ABI。内容哈希用于一致性检查，不是签名认证；算子 ABI 声明由算子作者提供，核心不会自动发现它是否正确。

第一版核心只支持 kernel 节点。完整 PDL 边字段进入校验和身份，但实验 Driver adapter 明确拒绝 PDL 和尚不支持的 launch 属性，不会静默降级成普通依赖。Event、allocator replay、模型 output tensor 及 Foundry kernel registry 的映射仍待接入。

组内 Ready 校验不是网络容错实现。实验协调器使用进程管道与有界等待；本地 CUDA 失败、缺失 rank 或不一致都会终止整组。资源的实际创建、销毁及 CUDA 错误由 backend/框架负责。

## GPU 验收方案与证据

在 CPU 阶段使用 `/usr/local/cuda/bin/nvcc --cubin -arch=sm_90` 编译 [`rank_template_kernels.cu`](../../experiments/rank_template_kernels.cu)，生成 binary SHA256，写入一份公共 `template.json`。编译和模板生成先于 GPU 分配。

两个节点：

1. `peer_sum`：读取 rank 0 和 rank 1 的输入，写入本 rank 的 temporary。
2. `rank_scale`：读取本 rank temporary，乘以 `rank + 1`，写入本 rank output。

每轮输入有 256 个值。第 `j` 轮、rank `r` 的输入为 `16*j + r + i%7`，期望输出为 `(32*j + 1 + 2*(i%7)) * (r+1)`。这些小整数用 float 精确表示。它测试 peer 资源引用和本地计算，不是经过优化的 SGLang Custom AllReduce。

[`run_rank_template_proof.py`](../../experiments/run_rank_template_proof.py)启动两代全新的 rank 进程，每代执行三轮。每代重新分配内存、交换 IPC 句柄并构建各自 executable；第二代不接收第一代的资源或 Graph。程序为不同 rank/generation 设置不同的准备分配轨迹，但不要求 CUDA 必须返回不同的数值地址：资源有效性由本代分配与映射决定，不能以地址变化作为唯一证明。

每轮通过协调器确认所有输入写入完成后才启动 Graph；所有 rank 完成读取后才允许销毁 IPC 映射和输入。`capture_calls=0` 与 `per_rank_graph_archives_read=0` 描述这段明确的程序路径，不是对第三方框架的全局 profiler 计数。

| 检查 | 结果 |
| --- | --- |
| 独立进程 generation | 2；worker PID 分别为 2227201/2227202 与 2227776/2227777 |
| 每代公共模板身份 | 相同：`add6f71c10d78632a5889ea35330e1bc9b5c9ab1c87f56921e0616fc28bd41f8` |
| 输出验收 | 2 generation × 2 rank × 3 round × 256 = 3,072 值，全等 |
| per-rank Graph 归档 | 无 |
| GPU capture | 无，显式节点构建 |
| GPU 清理 | 全部进程退出，监测为空后释放 |

GPU **4、5**，claim **`c_11ee25802dde4cae8ae013bd972a6ff0`**；北京时间 **20:44:01–20:44:19**。工作阶段设 90 秒上限；本轮一次通过。记录的 replay 秒数来自服务器同步边界，只是验收诊断，没有预热/统计设计，不作性能结论。

完整证据：[输出与公共模板](../../experiments/results/h20-2026-11-29-rank-template-proof/)、[构建/源码指纹](../../experiments/results/h20-2026-11-29-rank-template-proof/provenance.json)、[释放记录](../../experiments/results/h20-2026-11-29-rank-template-proof/proof.release.json)。取回文件后另在 CPU 逐项重新计算全部参考输出，全部通过。

GPU 验收之后补强了模板输入完整性检查、严格整数类型检查和 Ready 的节点/边比较，并增加 CPU 模板生成 CLI 与结果写入失败时的释放保护。绑定拒绝条件已用 CPU 回归覆盖；这些改动不改变已验收的有效 CUDA 执行路径，未因此重复申请 GPU。实际 GPU 时使用的源文件哈希单独保留，未将其改写为后续版本。

## 与真实 TP4 模型之间的差距

[`audit_sglang_template_bindings.py`](../../experiments/audit_sglang_template_bindings.py)只读检查 batch 1/39、四 rank 共 8 张图，得到 25 个内核符号。每张代表图有 1 个 EventRecordNode 和 1,094 个 KernelNode，覆盖 embedding、GEMM、Attention、normalization、RoPE、通信、copy 等路径。分类按符号作粗粒度索引，不当作已恢复的语义。

[清单](../../experiments/results/h20-2026-11-29-rank-template-proof/sglang-abi-gap.json)明确标记 `full_model_semantic_binding_ready=false`：

- 已知通信 wire layout 还不等于完整的当前资源声明；仍需要 peer 表、epoch、buffer、输入行等语义映射。
- cuBLAS 等打包参数没有完整的语义 recipe，不能因某些字段是 8 字节就视为地址。
- Event、PDL、cluster/launch 属性必须在 Foundry adapter 中正确保留。
- 不能将生成旧 JSON 的任意 patch 列表包装成免 capture 接口；非代表 rank 的绑定仍须由当前资源初始化生成。

本轮依照预先设定的停止条件，没有对 opaque 参数逐个猜测、反复申请 GPU；采用已知 ABI 的受控计算与 peer 资源验证公共接口。**受控机制已通过，真实模型接入仍未完成。**

## 验证与下一步

15 项相关 CPU 测试通过，其中核心新增 9 项，覆盖序列化与篡改、打包 ABI、不同 rank 的内核变体、资源范围和 generation、scalar 溢出、PDL 身份、环、缺失/重复 rank；另复用离线模板与完整 DAG 测试。

下一步把核心接到 Foundry adapter：先补其事件/属性/依赖表达和真实内核 registry 的显式映射，再选有公开参数接口的计算算子与通信资源接入同一绑定协议。保留这个可运行的小算例作为强制回归；不为了跑通整模型而扩大 opaque 复制范围。模型级 GPU 验证须重新固定可重建的 Foundry 源码与二进制对应关系，并单独预约。

复现入口（CPU 编译和生成模板需先于领取 GPU；`run_rank_template_proof` 会消费并释放传入的专用 claim，勿传仍有其他作业依赖的分配）：

```bash
/usr/local/cuda/bin/nvcc --cubin -arch=sm_90 \
  experiments/rank_template_kernels.cu -o /new/run/kernels.cubin
python -m experiments.rank_template_program \
  --binary /new/run/kernels.cubin --output /new/run/template.json
python -m experiments.run_rank_template_proof \
  --template /new/run/template.json --binary /new/run/kernels.cubin \
  --gpus <GPU0> <GPU1> --claim-id <DEDICATED_CLAIM> --output /new/run/proof.json
python -m unittest tests.test_graph_template tests.test_rank_template_evaluation \
  tests.test_rank_archive_structure -v
```

CUDA Driver 的 context、Graph 节点和 IPC 语义参考 [NVIDIA Graph API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GRAPH.html)与 [IPC 内存 API](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/group__CUDA__MEM.html)；实际 Python 签名在 h20 安装的 `cuda.bindings.driver` 上于 CPU 阶段核对。
