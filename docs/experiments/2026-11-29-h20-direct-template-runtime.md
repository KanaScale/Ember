# Runtime 直接消费跨 rank Graph Template：Qwen3-32B TP4

> 2026-11-29；`feature/cross-rank-graph-template`。直接消费路径已实现并通过真实模型验收，没有展开完整旧归档。相对同源码普通加载，启动中位数小幅降低 0.214 s（约 0.6%），但图解析阶段反而增加约 32 ms，样本不足以确认机制带来了稳定启动收益。二进制归档体积减少 18.9%；未观察到明确吞吐收益。

## 实现改变了什么

上一轮桥接先把公共描述和 rank 参数组合成四份完整 `.cugraph` / JSON，再调用原 loader，额外还原约 13.5 s。本轮去掉这个环节，修改 C++ 的 section reader：

- 每个 shape 只有一份 `.ets` 公共结构，包含节点、完整依赖边、PDL、事件、属性、参数索引、allocator/generator 元数据。
- 每个 rank 的 `.erb` 包含参数段、extra argument buffer、输出元数据和内核二进制身份数组。小型 `.ert` 描述符标明 rank 与两个文件的身份。
- C++ 对公共文件和绑定文件做只读 `MAP_SHARED` 映射，`section_ptr()` 直接返回相应段的地址，内核查找单独读取本 rank 的二进制身份。映射所有权覆盖后台构建的生命周期。
- 旧 `BinaryGraphFile::data` 在直接路径保持为空；没有通过 memfd、临时文件或完整内存镜像重建旧图。各 rank 仍在自己的 CUDA context 中创建 Graph/GraphExec。
- SGLang 根据 `.ert` 枚举图，保留既有 capture 顺序与跨 shape 的 9 template / 55 member 构建流程；虚拟 `.json` 名称只用于原有命名与索引协议，磁盘上没有对应的完整节点 JSON。
- TP4 通信校验直接读取二进制 section view。普通基线也使用同一二进制校验，不把删除 JSON 读取的收益只留给模板组。

格式与 CPU 视图实现见 [`direct_template.py`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/direct_template.py)，Runtime 补丁见 [`prepare_foundry_direct_template.py`](../../experiments/prepare_foundry_direct_template.py) 与 [`direct_template_reader.inc`](../../experiments/direct_template_reader.inc)。这仍是 **capture-backed**：参数来自既有全 rank capture；尚未解决整模型语义绑定或减少非代表 rank capture。

## 构建身份与 CPU 前置验证

此前实际使用的 rc5 wheel 没有可核对的完整源码身份，因此本轮没有把一个相近源码快照说成相同二进制。先将服务器 `pr_exact_20261118/foundry` 的源码复制到独立目录，以内容哈希固定，再用相同 Torch 2.14.1+cu130、Boost 1.90.0、CUDA 13.0 重建普通基线。保留该产物后，只修改三个加载器源码文件并加入一个 reader，再构建直接路径。

两个 overlay 保留已验收的 Python loader、TP4 hooks/pins，独立替换相应 C++ 扩展与配套 hook。候选身份检查必须逐项匹配扩展、hook、枚举器和校验器哈希，不接受任意换库。新基线也须先通过与原生模型参考的完整输出校验。构建最初因 PATH 中 CMake 3.22 不满足要求停止，改用服务器已有的 CMake 4.4；未修改系统依赖或占用 GPU。

CPU 检查包含：

1. 同名四 rank 图集合一致；共享段不同则拒绝。完整属性不可用、错误 rank、内容校验失败和越界 section 均拒绝。
2. Python 核对每一段内容和每个 rank 的内核身份，不通过猜测地址重写 opaque 参数。
3. 使用与 Runtime 相同的 C++ reader 编译 CPU 校验程序，对 **256 图、288,524 节点**逐段与源归档比较，通过；完整图缓冲为 **0 B**。实验结束后再次通过同一检查。
4. JSON 原校验、普通二进制校验和直接 section-view 校验，四 rank 的通信审计结果完全相同。
5. 相关 18 项 CPU 测试通过；包括共享结构/绑定分离、错 rank、损坏文件、通信 ABI/注册边界，以及候选库或适配器被修改时拒绝运行。

容器映射时做 CRC32 与范围检查；CPU 打包和 Python 校验另外使用 SHA256。这里不把 CRC32 称为密码学身份认证，也不把格式检查视为可加载任意未知版本的保证。

## 真实模型验收

模型、工作负载和通信路径沿用 Qwen3-32B BF16 / SGLang 固定 fork `b8eab207…` / TP4 pull 恢复。GPU 0–3 属同一 NUMA 组、GPU 间 NV18；GPU 4–7 当时由其他用户使用。所有本轮比较使用相同的 0–3，不与此前 GPU 4–7 的绝对计时直接减算。

普通基线与直接模板各运行一臂受控用例，每臂 **308 请求、18,100 输出 token**。完整 token、EOS 与已验收的原生 Custom AR 参考一致；两臂真实 prefill/decode 形状一致，覆盖 38/39 边界与 64→38 切换。每 rank 的 64 图、3,354 行通信注册和当前 workspace 检查通过。

Foundry 会在执行池预热和正式构图时各读取 64 图，因此每个直接模板服务有 **4 × 64 × 2 = 512 次直接视图读取**，全部记录 `materialized=0`。最初控制器按一次读取错误地要求 256，导致请求完成后停止。随后核对固定源码，并用已保存的完整输出、执行 traces 和两次读取日志完成 CPU 验收；**没有重跑这两个模型服务，也没有把停止误判成 Runtime 错误。**

全部 10 个正式服务的 40 rank 通信检查通过；磁盘上始终没有完整 `.cugraph` 或 `graph_<数字>*.json`。

## 实际模型计时

正确性阶段后移除形状诊断，恢复原始 worker。启动和吞吐分别按普通→直接→直接→普通运行四个独立服务。计时全部在 h20，HTTP 客户端使用 loopback。以下是热文件缓存下模型进程启动至首个 16-token 请求完成，不含包下载、离线打包或实验前置检查；本轮没有包还原步骤。

| 启动臂 | 普通加载 | 直接模板 | 直接模板节省 |
| --- | ---: | ---: | ---: |
| 第一对：普通→直接 | 35.617 s | 35.330 s | 0.286 s |
| 第二对：直接→普通 | 35.651 s | 35.510 s | 0.142 s |
| 两服务中位数 | **35.634 s** | **35.420 s** | **0.214 s，约 0.6%** |

四个首请求的完整 token 相同。这个小幅同向差异未达到此前预设的 0.5 s 投入门槛，也不能因两对都为正就声称统计显著或稳定收益。分阶段证据尤其限制了归因：

| 阶段；四 rank 范围 | 普通加载 | 直接模板 |
| --- | --- | --- |
| Phase 1 解析/准备 shell | 10.9–11.3 ms | 42.1–44.4 ms |
| Phase 2 构建 | 297.9–302.9 ms | 293.0–301.3 ms |
| restore | 0.313–0.317 s | 0.339–0.349 s |
| LOAD per-shape preparation | 1.297–1.312 s | 1.300–1.344 s |

直接路径没有降低这些已测 Graph 阶段；新增映射、描述符和校验路径使 Phase 1 更慢。没有单独拆出 CRC32 的耗时，不能把约 32 ms 全归给它。整模型首请求约 0.214 s 的改善尚无足够因果归因，因此结论是“观察到小幅端到端差异”，而非“已证明模板构图加速”。各 rank/阶段存在重叠，不能简单相加。

### 吞吐回退检查

每服务预热后测并发 1/32/64、各三轮、每请求 64 token。表内先取服务内三轮中位数，再取同模式两个服务中位数。

| 并发 | 普通 token/s | 直接模板 token/s | 相对变化 | 两对相邻变化 |
| --- | ---: | ---: | ---: | --- |
| 1 | 125.32 | 125.30 | −0.01% | −0.19%、+0.16% |
| 32 | 2,578.11 | 2,581.19 | +0.12% | −0.18%、+0.42% |
| 64 | 3,719.46 | 3,709.69 | −0.26% | +0.04%、−0.56% |

未观察到明确吞吐收益，配对方向不一致。所有异步请求完整结束，但四个性能臂的重复 token 一致性标志均为 false；它们不作为 bitwise 等价验收。模型正确性依据前述受控形状实验。没有为异步序列种类或这些小差异继续扫矩阵。

## 存储与内存边界

为避免把删除 JSON 的收益当成跨 rank 共享，普通存储基线扣除了所有完整节点 JSON，仍保留二进制图、kernel packs 和必要元数据：

| 未压缩可加载归档 | 字节数 |
| --- | ---: |
| 普通 binary-only 对照 | 256,959,050 |
| 直接模板 | 208,449,131 |
| 减少 | **48,509,919（18.88%）** |

直接包中共享段总量 17,022,224 B，四 rank 绑定总量 150,362,464 B，其余是内核包、元数据和索引。源归档的完整二进制图总量为 216,042,816 B；直接 reader 不再把它们装入完整 `data` 向量，而是使用 section mappings。**这是已验证的表示/缓冲分配变化，不是整个模型进程 RSS 或 GPU 显存减少的测量。** 本轮没有以未压缩体积变化外推压缩包、网络部署或显存收益。

离线生成直接包并做 Python 全量比较用时约 1.470 s，发生于部署准备阶段；它不是每次模型启动的步骤，也不是本轮启动数据中的“包还原”。

## 决策与下一步

本轮完成了用户要求的“Runtime 直接消费”，没有继续优化上一轮展开器。该机制已有真实模型正确性、启动和吞吐数据，可以作为后续架构实验的基线。

目前仍不能将其表述为有显著模型性能收益的完整 Graph Template 方案。纯加载表示层的空间有限：现有构建仅约 0.3 s，主体准备仍需要执行，全部 rank 的捕获依赖也未消除。下一项有价值的工作应让框架输出当前资源绑定，并验证它确实减少非代表 rank capture 或逐 shape 准备；不继续用 CRC 开关、压缩参数或重复短测追逐不足 1% 的变化。无法解释的 cuBLAS 等 opaque 参数继续明确标为未支持的语义绑定。

## 复现、证据与资源释放

[完整结果及日志](../../experiments/results/h20-2026-11-29-direct-template/)、[分析汇总](../../experiments/results/h20-2026-11-29-direct-template/analysis.json)、[源码与构建身份](../../experiments/results/h20-2026-11-29-direct-template/build-provenance.json)、[归档对照](../../experiments/results/h20-2026-11-29-direct-template/archive-inventory.json)已取回本地。本地重新分析与服务器结果完全一致。

CPU 入口：`prepare_foundry_direct_template.py` 对三个源文件做哈希检查后打补丁；`prepare_direct_template_model.py` 创建两个 overlay 的精确来源清单、生成直接包并完成三路通信审计；`direct_template_cpu_check.cpp` 编译实际 reader 做全量核验。GPU 入口为 `run_direct_template_model.py`，分析入口为 `analyze_direct_template_model.py`。使用步骤补充在 [实验 README](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/README.md#runtime-直接消费跨-rank-模板)。

三次专用 claim 均使用 GPU **0/1/2/3**，北京时间：

- `c_683b9ac3e0ba4892a43b3b9812f67621`：22:43:01–22:45:03，模型正确性两臂。
- `c_8ea6b0f113514da480e5220df28952ac`：22:47:11–22:53:25，四次启动和前三个吞吐臂。
- `c_55986a1ddad94565a91c8804cc58c2eb`：22:54:23–22:55:27，最后一个普通吞吐臂。

第二次 claim 的剩余窗口不足原先“300 s 工作 + 120 s 清理”门槛，因此在最后一臂启动前停止并释放。最后一臂只运行一次，改用 180 s 绝对工作时限与 120 s 清理余量；CUDA 图、模型命令和性能负载未变，但中间有约一分钟重新申请/准备间隔，已保留原日志。运行器同时补充 preflight 后重新检查剩余时间及绝对闹钟，超时先退出工作区，再清理进程组。前九臂与最后一臂的 runner 源码哈希分别记录。

所有 claim 均在原定 23:00 前提前释放，最终 GPU 0–3 无残留进程，诊断 worker 已恢复。工作保留在实验分支，未合并 main。
