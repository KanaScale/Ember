# vLLM 两阶段 SAVE：修正流程后编译 LOAD 通过

## 结论与更正

**补齐上游要求的第二阶段 SAVE 后，当前单卡编译 LOAD 可以正确完成。** 原生 compiled、正式 SAVE、独立 LOAD 每臂 4 请求、64 个生成 token 完全一致；40 个执行 step 的请求形状一致，其中纯 prefill 2、mixed 6、decode 32。实际 Foundry 模式分别为 save/load，没有回退到 native。

此前[编译边界实验](2026-11-29-h20-vllm-compile-boundary.md)只运行了首次 SAVE，随后两次 LOAD 停滞。这是本次实验流程遗漏，并非上游未知的新兼容性问题。失败证据仍保留，但不能再据此称当前配置无法恢复。原生图外编译开关的局部因果诊断仍有效；本轮没有新测服务吞吐或恢复收益。

## CPU 复核依据

实际 Foundry checkout 的 `docs/vllm/overview.md` 与 `memory-consistency.md` 明确规定：第一次 SAVE 做容量 profiling，写入 warmup state；第二次 SAVE 复用该容量、跳过 profiling，生成确定布局的正式归档；LOAD 同样跳过 profiling。此前遗漏的是第二步。

原归档有 6 张图，只有 4 个 runtime identifier：8 和 4 的 bucket 各重复两次。vLLM `profile_cudagraph_memory` 先临时捕获前两张图，清除后才正式捕获。Foundry 当前 `identifier_to_index` 字典保留最后同名条目；逐图 finish 只重放被选条目的分配事件，不自动处理前面的条目。分配重放允许 cursor 向前跳，因此不能把“没有地址偏移报错”当作初始化一致的证明。

原图 0 含 54 MiB 分配记录（2 + 32 + 20 MiB），而后来的 batch-1 decode 图中，56 个 8-byte 参数值落在其中 32 MiB 范围，来自 cuBLAS split-K reduce 节点。这是 workspace 依赖的具体静态线索；**未做参数 ABI 解码和 GPU 内存检查，不把数值命中当作每个值都是指针的证明，也不把某个 kernel 宣称为已定位的卡死点。** 本轮因果干预是修正整个 SAVE 生命周期，未单独证明 32 MiB 资源就是唯一根因。

新增 [`vllm_archive_preflight.py`](../../experiments/vllm_archive_preflight.py) 保存图选择、分配事件和输出元数据，并接入实验入口，在预约检查和 CUDA 导入前拒绝重复标识的 LOAD。两项 CPU 测试通过，实际旧归档用无效 claim ID 也首先在此处拒绝。它是当前实验的保护条件；没有重复标识不等于已经证明 SAVE pass 2 或全部地址兼容。

## 本次干预与验收

保持原 Qwen3-1.7B BF16、H20 GPU 4、vLLM `eed7819`、Torch 2.11.0、Foundry `pr_exact_20261118` 构建、编译开关、bucket 1/2/4/8 和请求负载。只改归档生成阶段：

1. 保留首次 SAVE 和两次失败 LOAD 的全部文件。
2. 在新 `vllm-foundry-two-pass-2026-11-29a/archive` 中仅复制首次的 `warmup_state.json`；没有复制旧图、kernel binary 或 allocator events。种子文件哈希已保存。
3. 使用相同容量配置和原有编译 cache 运行正式 SAVE。日志明确跳过 KV profiling；新归档只有四张图，无重复标识。
4. 独立进程运行编译 LOAD，90 秒上限。全部请求结束，输出与原生 compiled/正式 SAVE 完整相等，实际 batch 与图模式序列相等。

两次进程都在 h20 本机执行。结果文件取回后比较，不把 SSH 传输时间计入实验。没有增加默认关闭编译的 LOAD 臂，因而这里只确认编译 LOAD 的功能可行性，不报告开关恢复性能。

完整[结果、日志、图审计与种子来源](../../experiments/results/h20-2026-11-29-vllm-two-pass/)。GPU claim `c_17749dba4ff64333bb386e1c96261885`，GPU 4，北京时间 **19:28:11–19:30:03**，进程退出、监测为空后释放。

## 复现入口与下一步

CPU 先检查目标 rank（Python 3.11+，无需 Torch/GPU）：

```bash
python -m experiments.vllm_archive_preflight /path/to/archive/rank_0 --output /new/path/audit.json
```

正式运行仍使用 `experiments.vllm_execution_probe --mode save/load --foundry-config ... --arm compiled`；必须先完成该 Foundry checkout 文档规定的两阶段 SAVE，不能把 SGLang 的单次 SAVE 流程套到 vLLM。后续已完成[正式 LOAD 同图编译开关对照](history.md#2026-11-29-h20-vllm-load-branch)，支持复用现有能力，无需新增编译恢复机制。不能把修正流程当作新的 co-design 贡献。

手工复制步骤现已固化为 [`prepare_vllm_second_save.py`](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/prepare_vllm_second_save.py)，[操作顺序](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/README.md#vllm-两阶段-save-的准备与验收)明确区分 CPU 准备、正式 SAVE、审计和独立 LOAD。真实容量种子的 CPU 验证通过，哈希与本次干预相同；保留[准备记录](../../experiments/results/h20-2026-11-29-vllm-second-save-preparation/)。该新目录尚未运行正式 SAVE，不能用作 LOAD 归档。

本次复盘：在陌生集成上先读实际版本的生命周期要求，再建立实验矩阵。第一次失败应先核查前置条件，不能先增加第二个 GPU 开关臂。入口保护与可追溯阶段记录比继续扩大扫描更直接。
