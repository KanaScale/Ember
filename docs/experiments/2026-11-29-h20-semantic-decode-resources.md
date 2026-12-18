# 真实模型的注意力资源绑定与初始化计划消除

日期：2026-11-29；分支 `feature/cross-rank-graph-template`。

## 目标与本轮边界

继续推进 Runtime 直接消费后的资源语义绑定，尝试减少非代表 rank 的准备工作。实际实现覆盖 **FlashInfer 解码注意力的资源准备**：用各 rank 当前的缓冲区和显式内核实现键完成初始化，将按请求生成计划的责任留给原生 replay 前的 metadata 阶段。

这不是整模型参数的语义重绑定。四 rank 的 `.erb` 参数段、GEMM 等 opaque 参数以及 Foundry 确定性分配布局依然来自先前完整 capture；没有消除非代表 rank 的完整 SAVE capture，也没有重新解释注意力内核的 384 字节打包参数。这里把“框架资源准备契约”和“Graph 节点参数 ABI”分开验收。

## 为什么选择这项实验

固定 SGLang 源码的 LOAD 已经用归档恢复替代完整 forward/capture，但仍运行原有逐形状准备循环。FlashInfer 对每个形状创建 wrapper，然后执行一次初始 `begin_forward`；正式请求的 `init_forward_metadata_out_graph` 又调用 `fast_decode_plan`，生成当前请求所需的计划和工作区内容。

初始调用同时承担两种责任：建立 wrapper 的内核实现、dtype 和本地资源引用；为虚拟请求生成一个计划。LOAD 不执行虚拟请求的 forward，后者可在明确检查重放前规划的条件下省去。实验保留原始 wrapper 构造和分配顺序、输入元数据更新、通信注册及全部 Graph 构建，只分离这两种责任。

## 实现与拒绝条件

- [`DecodeRecipe`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/decode_resources.py) 仅含 batch、head 数、head dimension、FA2 实现类型、dtype、page size、layout；不含 rank 地址或保存的计划向量。四 rank 产生相同的每形状 recipe identity。
- [`semantic_decode_preparation.py`](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/semantic_decode_preparation.py) 通过源码哈希固定 SGLang backend 和 FlashInfer planner。它从当前 wrapper 提取 float/int workspace、indptr、indices、last-page-length，tensor-core 路径还包括 qo-indptr，校验当前逻辑设备、owner、类型、连续性和容量。
- 内核实现通过当前进程的 FlashInfer module registry 解析；没有复制其他 rank 的模块对象、workspace 内容、裸地址或 `_plan_info`。
- 对照组按原路径初始化并记录本地资源布局；候选组必须逐形状匹配独立对照进程的地址、大小、类型和 owner。这个检查承认仍依赖固定 VMM 布局，不能表述为支持任意重定位。
- 候选初始化令 `_plan_info=None`。每形状首次重放前必须已有原生请求计划，否则拒绝执行。请求期间继续由原生 `fast_decode_plan` 写入当前元数据；没有引入每 token 的跨 rank 绑定或 IPC。
- 验收配置限定 TP4、BF16、head dimension 128、page size 1、NHD、单 wrapper 的普通 decode；实测每 rank 为 16 个 query heads、2 个 KV heads，使用 tensor cores。适配器拒绝 cuDNN、滑窗、交叉注意力、自定义 JIT、不满足声明的几何或缺少参考布局；其他模型和 head 配置未验收。
- GPU 入口 [`run_semantic_decode_model.py`](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_semantic_decode_model.py) 保留同机计时、源码清单、240 秒单臂工作时限和 120 秒清理余量；每阶段完成即释放 claim。

资源对象由原生 wrapper/runner 持有，生命周期覆盖 Graph replay；实验适配器不另建独立的设备内存所有者。现有 `GraphTemplate.bind()` 的完整 typed-kernel ABI 验收没有因此自动扩展到整个模型。

## 正确性与实际节省的工作

Qwen3-32B BF16，TP4，h20 GPU 0–3；同一已验收的直接模板归档、Foundry 扩展和 SGLang fork。先运行原始准备和显式绑定两个独立服务，每组 308 请求、18,100 输出 token，覆盖 38/39 算法边界及 64→38 切换。

两组完整 token、EOS 和实际 prefill/decode 形状均与前次直接 Runtime 的已验收结果一致。各 rank 的 64 个形状都完成资源匹配；初始注意力计划调用由每 rank 64 次降为 0。因此全组消除 256 次初始计划，其中非代表 rank 1–3 消除 192 次。这个计数指明确替换的初始化调用，不是 CUDA capture 次数或整模型执行次数。

GPU 前的 12 项相关 CPU 检查通过，最后扩展至 23 项全部通过，包括错误 owner、缺失资源、容量/类型错误、未准备计划禁止重放，以及既有通信注册、直接模板、来源检查和归档回归。10 个正式服务的 40 rank 通信审计通过，每个直接模板服务仍有 512 次 `materialized=0` 视图读取。

## 性能与决策

正确性阶段后恢复原始 worker；启动和吞吐各运行四个独立服务，顺序为原始准备→绑定→绑定→原始准备。所有计时和 HTTP 客户端均在 h20/loopback；比较的是热文件缓存下进程启动至首个 16-token 请求完成，不含离线归档准备、下载和实验前置检查。

| 启动顺序 | 原始准备 | 显式绑定 | 绑定节省 |
| --- | ---: | ---: | ---: |
| 第一对：原始→绑定 | 34.933 s | 34.751 s | +0.181 s |
| 第二对：绑定→原始 | 34.513 s | 34.948 s | −0.434 s |
| 两服务中位数 | **34.723 s** | **34.850 s** | **−0.127 s** |

四个首请求 token 相同。两对差异方向相反，没有净启动收益证据。各次启动中最慢 rank 的准备阶段为原始 `1.304 / 1.300 s`，绑定 `1.355 / 1.336 s`；对应中位数 **1.302→1.346 s（增加约 3.34%）**。这个最大 rank 时长是阶段代理指标，并非独立测得的全组 Ready 关键路径；没有把四 rank 的时间相加。

原始 64 次初始计划调用累计每 rank 约 0.040–0.146 s，绑定调用约 0.030–0.184 s，包含首个内核 module 解析等仍然必要的工作。调用次数归零没有消除其余模块准备和分配。尚未把剩余准备时间完整分解，不能把差异归因于某个未经单独测量的锁、GC 或分配器。

每个吞吐服务预热后，在并发 1/32/64 各测三轮；先取服务内中位数，再取同模式两个服务中位数：

| 并发 | 原始 token/s | 绑定 token/s | 变化 | 两对变化 |
| --- | ---: | ---: | ---: | --- |
| 1 | 125.48 | 125.05 | −0.34% | +0.13%、−0.80% |
| 32 | 2,581.53 | 2,580.77 | −0.03% | +0.16%、−0.22% |
| 64 | 3,678.28 | 3,651.18 | −0.74% | +0.85%、−2.32% |

所有请求完成，但性能臂的重复输出一致性标志均为 false；它们不用于 bitwise 等价验收，正确性依据受控实验。配对方向不一致，不能宣称吞吐收益，也不能凭小样本排除回退。首次 replay 的检查在两组都存在；适配器不是无需代价的默认生产路径。

**决策：保留默认关闭的语义准备原型和负结果，停止此初始化计划优化的调参，不继续扩大负载矩阵。** 它没有达到先前“端到端减少 0.5 s 或关键准备阶段减少 15%”的投入门槛。下一步更换问题层级，推进参数来源导出，而非继续减少这类短初始化调用。

## 对下一阶段规划的约束

本实验说明可以把一个真实算子资源的准备责任从虚拟 capture 流程分离出来；它没有证明当前模型已能仅从代表 rank 的模板构建其他 rank。继续减少完整 capture 的必要条件是让算子/编译器提供参数来源，而不是扩大保存地址的复制范围。

下一阶段必须先处理前端语义导出：明确权重/激活/通信资源的逻辑身份，以及 GEMM 库调用描述、算法和 workspace 的来源。对 opaque 库参数，需由库或调用层重新生成，不以跨 rank 字节差分推断指针。验收应要求至少一个非代表 rank 在没有自身完整节点归档、没有完整模型 capture 的条件下生成绑定，并覆盖计算和通信两个算子家族；否则仍只属于准备层优化。

本轮不删除完整 capture 的后备路径，不把省掉初始化计划登记为免 capture 成果，也不因小幅性能波动扩展更多 batch 或参数扫描。

## 证据与资源释放

[完整结果](../../experiments/results/h20-2026-11-29-semantic-decode/)、[计时分析](../../experiments/results/h20-2026-11-29-semantic-decode/analysis.json)、[实际实现指纹](../../experiments/results/h20-2026-11-29-semantic-decode/implementation-provenance.json)已取回本地；导出清单逐文件 SHA256、本地重新分析和当前实现指纹全部一致。源码从正确性到最后一组吞吐保持不变，没有在测量之间调节实现。

三个专用 claim 均使用 GPU 0–3，以下为北京时间实际使用窗口，原定截止均为次日 00:00：

- `c_45f1a68c4ae34d69b736ea82f6623808`：23:22:45–23:24:44，受控正确性。
- `c_aad44934b4d9472fb3109cbd20ad0b26`：23:25:10–23:28:27，启动 ABBA。
- `c_ca27db22be884a8da24354df837e7c77`：23:28:58–23:32:43，吞吐 ABBA。

均已提前释放，最终监测 GPU 0–3 无残留进程；原始 worker 哈希确认恢复。未合并 main，也没有修改已有归档或默认启用该实验路径。
