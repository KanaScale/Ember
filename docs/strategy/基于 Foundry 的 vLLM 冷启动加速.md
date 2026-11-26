# 基于 Foundry 的 vLLM 冷启动加速

参考资料： https://github\.com/foundry\-org/foundry

# Foundry 当前支持现状（与本项目相关）

- SGLang：single GPU / DP / TP / EP 已验证；decode \+ optional prefill。

- vLLM：single GPU / DP / MoE\+DeepEP 已验证；TP 🚧；decode\-only。

# 目标 

Foundry 是用来加速 CUDA graph 创建的系统，而 CUDA graph 是目前引擎启动的瓶颈之一。 

目标：让 vLLM TP=2 完成 SAVE → LOAD，并显著降低“启动到首个成功请求”的时间。

|项|建议|
|---|---|
|模型|Qwen3\-32B dense，BF16，TP=2|
|硬件|2×H20，单机 NVLink|
|模式|vLLM 标准 decode full CUDA graph|

## 现有方案

### 方案 A：Foundry 官方方案——Template\-based Graph Sharing

参考：

- 论文 §4\.2\.2 \(Inter\-Rank Graph Sharing\)

Foundry 的核心设计是：尽量只在单 GPU 上进行 CUDA Graph capture，然后通过修改 rank\-dependent communication state，将 Graph Template 恢复到多个 GPU rank 上。

问题：

- NCCL communicator等状态没有给出明确的方法恢复

- vllm支持custom allreduce，可能需要单独适配

- etc\.

### 方案 B：民间方案——Per\-Rank Graph Persistence

参考项目：

[https://github\.com/lokashrinav/vllm\-cold\-start](https://github.com/lokashrinav/vllm-cold-start)

该项目通过 fork Foundry 实现了 vLLM TP=2 的实验支持。

其核心思路是放弃跨 Rank Graph Sharing，让每个 rank 独立执行 Graph SAVE 和 LOAD

细节：

- 将 Foundry 初始化延迟到每个 Worker subprocess 的 `Worker.init_device`。

- 协调所有 rank 的 SAVE / LOAD 模式，避免 collective 不匹配。

- 关闭 vLLM Custom AllReduce，强制使用标准 NCCL。

问题：

- NCCL 等第三方组件的 allocation 不一定经过 Foundry VMM allocator。

- 关闭Custom AllReduce可能会影响性能



## 可以探索的方向

### A\. 两种方案的实现原理

1. Foundry 目前如何实现跨 Rank Graph Sharing？

- Foundry 论文中的实现方式是：用单 GPU 配合 NVSHMEM stub layer 模拟通信，捕获一张 CUDA Graph Template，然后各个 rank 在 LOAD 时 patch 自己的通信状态。

- 但 Foundry 目前还没有具体的实现代码，甚至 NVSHMEM stub layer 也属于待完成的状态。当前 foundry 和 vllm 集成中实现的 DP、EP 都是 rank\-wise 的 SAVE/LOAD，即方案 B。 

https://github\.com/foundry\-org/foundry/blob/main/ROADMAP\.md

2. NCCL / NVSHMEM stub 是如何工作的？

- stub 层主要做代理工作，它提供兼容的通信调用入口，拦截程序发起的 NCCL / NVSHMEM 通信操作，并根据当前模式决定如何处理。

- 在跨 Rank Graph Sharing 中的作用：

    - SAVE 阶段： 由于只有一张 GPU，无法执行需要多个 Rank 参与的真实 Collective Communication。Stub Layer 拦截通信调用，执行 Dummy Communication（模拟通信），使 CUDA Graph Capture 能够继续进行，并保留可供后续替换的通信节点信息。

    - LOAD 阶段： 各个 Rank 加载 Graph Template，将原来的 Stub 函数句柄替换为真实通信 Kernel 的函数句柄，并更新 Rank\-specific Arguments（如 Rank ID、通信状态等），从而恢复各 Rank 的真实通信能力。

3. LOAD 阶段具体需要 patch 哪些通信状态？

- Kernel Function Handle

    - 将 SAVE 阶段使用的 Stub Function Handle 替换为真实通信 Kernel 的 CUfunction 句柄。

    - 保证恢复后的 Graph 能够调用真正的 NCCL / NVSHMEM 通信 Kernel。

- Rank\-specific Arguments

    - 更新与 Rank 相关的参数，例如 rank\_id、world\_size、PE ID 等。

    - 保证通信 Kernel 知道当前执行者的 Rank 身份及通信范围。

- Communication State / Resources

    - 恢复各 Rank 自己的通信上下文，例如 NCCL Communicator、NVSHMEM Team 等。

    - 确保通信缓冲区、对端 Rank 映射及相关设备端通信状态正确。

    - 如果通信资源的 GPU 指针发生变化，还需要相应更新引用这些地址的节点参数。

4. 民间方案如何记录和恢复 Foundry allocator 之外的显存分配？

对于 NCCL、cuBLAS 等第三方库产生的非 Foundry 显存分配，采用 Passthrough Recording（旁路分配记录）机制，记录 SAVE 和 LOAD 阶段的分配信息，再通过地址重映射修复 CUDA Graph 中的指针参数。

- SAVE 阶段：记录非 Foundry 分配事件

    - 在初始化 NCCL 等第三方库时，暂时停止 Foundry 的 Bump Allocator，使这些库通过原生 CUDA 分配接口申请显存。

    - 开启 Passthrough Recording，记录非 Foundry 分配事件，包括分配来源（source）、GPU 虚拟地址（ptr）和分配大小（size）。

    - 初始化完成后，重新启用 Foundry Allocator，但继续保持旁路记录，以捕获后续初始化和 Graph Capture 过程中产生的非 Foundry 分配。

    - 最终将这些分配事件保存到 metadata\.json 中。

- LOAD 阶段：重新记录分配事件

    - 在对应 Rank 上重新初始化 NCCL、cuBLAS 等第三方库。

    - 通过 NCCL Warmup AllReduce 等操作，触发相关通信缓冲区的重新分配。

    - 开启 Passthrough Recording，记录本次运行产生的新分配事件，获得新的 GPU 虚拟地址和分配大小。

- 建立新旧地址映射表

    - 根据分配大小匹配 SAVE 和 LOAD 阶段的分配事件，采用 Size\-based Greedy Matching（基于大小的贪心匹配）。

    - 对于匹配成功的事件，计算新旧地址之间的偏移量： `Delta = Addr_new - Addr_old`

    - 建立旧地址范围到新地址范围的映射表。

- Patch CUDA Graph 参数

    - 扫描保存的 CUDA Graph，检查 Kernel Node 参数中的指针值。

    - 如果某个指针落在需要重映射的旧地址范围内，就加上对应的偏移量：`Addr_patched = Addr_old + Delta`

    - 同时处理 Memcpy Node、Memset Node 中的相关地址参数。

    - 对于未能通过事件匹配修复的剩余非 Foundry 地址，还可以通过 CUDA VMM 在原虚拟地址处预先映射实际显存，作为兜底。

https://github\.com/lokashrinav/vllm\-cold\-start/blob/master/src/vllm\_profile\_cache/foundry\_graphs\.py

https://github\.com/lokashrinav/vllm\-cold\-start/blob/master/README\.md

5. 两种方案分别需要修改 Foundry 和 vLLM 的哪些代码？

- 方案 A：



- 方案 B：

    - 官方 vllm 集成中已经提供 TP Recipe，按照 rank\-wise SAVE/LOAD 实现，可以基于此尝试端到端验证

    - https://github\.com/foundry\-org/foundry/tree/main/recipe/vllm



## 遇到的问题

### 一、Triton Autotune 与 CUDA Graph Capture 冲突

- 问题：第二次 SAVE 时跳过 KV profiling，直接加载第一次 SAVE 时的 AOT 编译产物，这时同一个 kernel 可能有多个已编译 Laucher，会触发 Triton 的 Autotune，它对不同的 Laucher 做 benchmark，试图找到最优选择，会调用设备同步。但此时 CUDA Graph Capture 已经开始，捕获期间不允许同步，导致报错。

- 解决方法：发现第一次 SAVE 时已经将最优 Laucher 配置写入了 `.best_config` 缓存，只是原代码下没有利用这个缓存来恢复。所以修改了 hooks 中的 `_patch_triton_autotune()`，通过哈希匹配找到最优 Laucher，绕开 Autotune。

### 二、TPOT 增长

- 问题：实验发现 bs=1/8/32/128 时均出现较大幅度的 TPOT 增长，0\.0% / \+0\.2% / \+1\.7% / \+3\.8%，而官方 README 中报告 SGLang 的相关实验 TPOT 变化基本在 0% 左右

- 解决方法：进一步排查发现，原因是普通 vLLM 开启了 `TorchDynamo`，而 foundry LOAD 默认将它关闭了。所以设置了 `FOUNDRY_LOAD_ALLOW_COMPILE=1` 时允许 Foundry LOAD 进行 `torch.compile`，实测 TPOT 已经基本无增长。

## 目前进度

- 使用官方提供的 vllm TP Recipe 为基础，修改 model 为 Qwen3\-32B，dtype=bfloat16，在 H20 服务器上跑通（方案 B）

- 实验一：5 次测量 普通 vLLM（开启 `TorchDynamo`） vs Foundry LOAD（关闭 `TorchDynamo`）

    - 启动到首请求完成：66\.54s \-\> 41\.65s，加速比 1\.60x

    - Graph Capture/Restore：21s \-\> 1s，加速比 21x

    - TPOT delta：bs 1/8/32/128：0\.0% / \+0\.2% / \+1\.7% / \+3\.8%

- 实验二：5 次测量 普通 vLLM（开启 `TorchDynamo`） vs Foundry LOAD（开启 `TorchDynamo`）

    - Init to `/health`：66\.061s \-\> 41\.441s，加速比 1\.59x

    - 启动至首请求完成 ：66\.335s \-\> 47\.186s，加速比 1\.40x

    - Graph Capture/Restore：21s \-\> 1s，加速比 21x

    - TPOT delta：bs 1/8/32/128：\-0\.1% / 0\.0% / \-0\.1% / \-0\.1%

目前方案 B 已经基本实现，正在研究方案 A 的实现方式，以及出现的问题如何解决。

最大的问题：Foundry LOAD 的执行时机早于部分运行时资源的初始化完成，导致参数 Patch 缺少必要的数据来源。

- 目前 Foundry 的 LOAD 启动时序早于 KV Cache 等运行时对象初始化完成。

- 这导致 Graph 恢复时，部分需要绑定的资源尚不存在：

    - KV Cache 尚未分配，无法获取真实的 K/V 地址。

    - 通信 Buffer 和相关通信状态可能尚未初始化。

    - 部分 Kernel Module 和 Function 尚未在目标 CUDA Context 中加载。

- Packed 参数缺少当前 Worker 对应的真实参数来源。

因此，即使已经完成 Graph 的离线解析和部分参数修补，也无法保证所有运行时参数都能正确恢复，更无法直接完成完整 Graph Instantiate。

如果 naive 的把 LOAD 放在所有运行时参数准备好后，可能导致并行变串行，造成性能损失，还需要设计更复杂的机制。

## 补充说明

### 一、关于 `TorchDynamo`

这里存在一个推理框架的差异：

- SGLang 默认关闭模型级 `torch.compile`，且它与 Foundry 集成时必须关闭。如果开启，部分 `@torch.compile` 装饰的函数可能在 CUDA Graph Capture 期间触发 Dynamo 编译，出现不兼容问题。

- vLLM 默认开启 `torch.compile`，在 vLLM 框架中编译和 CUDA Graph Capture 相对独立，基本不会出现并发不兼容问题。

所以官方对于 SGLang \+ Foundry 集成的处理方式是二者都不开 `TorchDynamo`，以控制变量，测得冷启动加速比 1\.5x 左右，TPOT 基本无变化。

实验二中对 vLLM \+ Foundry 的处理方式是二者都开 `TorchDynamo`，冷启动加速比 1\.4 左右，略低，TPOT 基本无变化。

### 二、关于方案 A

方案 A 为论文中给出的 Inter\-Rank Graph Sharing，目前没有工作实现过这个机制，且实现起来较为困难，可作为后续研究内容

- 需要先实现 NVSHMEM stub layer

- 需要保证不同 rank 的 Graph Topology 一致

- 需要把 stub 的 Function Handle 正确的替换成实际的通信函数 Function handle

- 需要正确处理可共享/Rank\-specific 的通信状态



