# 全模型共享模板：Runtime 源码审计

- 状态：完成有界源码审计；没有实现、编译或 GPU 验证。
- 版本：2026-11-30 本地 `feature/cross-rank-graph-template` / `7d20f76` 加已有 dirty、未跟踪实现；不可把 HEAD 或历史 GPU 结果当当前源码验收。
- 结论：直接模板读取器可复用，六类调用绑定可复用；当前仍是捕获归档分解加局部参数替换。全模型闭环缺语义资源注册、全部节点及输出元数据重建、当前函数资源绑定、跨 rank readiness 与生命周期闭环。
- 改动：仅本报告；生产文件只读。当前工具已成功选择 `ember-runtime` 注册角色。
- 验证：阅读指定源码、已有 CPU 测试与 checkpoint；本轮未运行测试。远端 CUDA/库/fork/overlay/build 当前身份未重新确认；历史身份沿用 checkpoint，不能判定旧基线已过时。
- 独立核验：待主 Agent 与独立 Reviewer 核对；以下源码事实不是新的模型正确性或收益证据。
- 资源：无 SSH、GPU、预约、模型作业；无需清理。

## 已实现与依赖边界

| 源码事实 | 证据 | 对全模型目标的影响 |
| --- | --- | --- |
| `.ets` 共享结构，`.erb` rank 参数/输出/二进制身份，`.ert` 描述；TP4 固定 | `ember/direct_template.py:14–17,48–65,78–101` | 能共享每个形状的结构；不是所有动态形状只用一张固定图。其他 TP 规模还需显式扩展 |
| 构建时四个 rank 都要求同一组 `.cugraph`，逐个读取、split，并复制非 graph 辅助文件 | `ember/direct_template.py:148–206` | “输出没有完整图文件”不证明构建过程不依赖非代表 rank capture；必须替换此构建入口 |
| 参数替换仅写 section 4/5，保留 section 9 输出元数据与 section 12 二进制身份 | `ember/gemm_binding.py:48–89,92–114`；`ember/foundry_template_archive.py:89–129` | 扩大算子覆盖到 100% 仍不足；需独立重建输出和函数资源 |
| 声明式 `GraphTemplate` 有资源 owner/group/generation、ABI、每 rank variant 与 collective_sequence 检查，但仅 kernel 节点 | `ember/graph_template.py:1–5,59–105,229–298` | 可借用契约与 CPU 校验；并非当前 Foundry 全节点后端或 communicator barrier 已实现 |
| `OperatorCall` 白名单只有四类 SGLang 算子，加 GEMM/copy 共六类；解析拒绝未知算子 | `ember/gemm_calls.py:7–8,84–124`；`ember/gemm_binding.py:12–31` | RMSNorm/fused-add、attention/merge、embedding/all-gather/softcap、通信需增加有明确语义的提供方 |
| 当前 call view 验证 dtype 名称、shape/stride/extent；资源解析验证 rank/generation/范围，资源字典没有 dtype/layout 字段核对 | `ember/gemm_calls.py:19–49`；`experiments/bind_model_gemm_calls.py:28–36` | 不能把当前检查表述为完整的资源 dtype/layout 兼容验证；框架须声明 view 与 storage 的合法关系 |
| 当前资源主要是权重与固定 `graph-arena`；generation 用 PID，布局来自 rank 的 `region_layout.json` | `experiments/bind_model_gemm_calls.py:28–42` | 需定义同进程多次重建/重绑的资源 epoch、布局来源及初始化保证；PID 不足以表达资源更新 |
| 当前对每 shape 的所有已覆盖 calls 建立局部 capture，保留 `(graph,stream,tensors,model)` 全局 `_owners` | `experiments/bind_model_gemm_calls.py:13,64–90,106` | 是局部 lowering capture，不是零 capture；成本/资源占用必须计入，生命周期目前以进程常驻保留为主 |
| C++ reader mmap 两容器、保存 owner；格式 2 为 memset 复制节点表，不生成完整归档 | `experiments/direct_template_reader.inc:44–48,75–128` | 可以保留直接消费设计；`materialized=0` 只说明不展开完整归档，不说明参数来源独立 |
| 格式 2 的 memset 校验节点类型、重复项和字段，不提供所有 memset 的资源归属/范围/生命周期证明 | `ember/direct_template.py:104–119`；`experiments/direct_template_reader.inc:98–123` | 新方案需把 memset 也纳入完整覆盖及资源验证，不能保留未声明的历史 dst |

## 必须补齐的 Runtime 工作（设计建议）

1. **完整来源与覆盖清单**：按 graph/shape/node/字段记录 `shared semantic`、`current resource`、`typed constant` 或 `legacy captured`。范围包含参数/extra、kernel variant、memset、事件、输出 tensor metadata、allocator/generator state。未分类项拒绝，不以少数算子统计替代全量清单。
2. **真正从代表模板生成本地 binding**：保留 `.ets` 共享结构的读取能力，但从空的本地绑定构建全部 sections，不预读旧 rank `.erb` 作为底稿。辅助文件逐项列出来源；`region_layout.json` 的布局配方必须能由共享契约和当前资源物化获得，不能默认为旧 rank 归档可复制。
3. **当前函数资源注册**：引入语义 kernel key → 当前 rank 的 module/function、二进制身份、ABI 与全部执行属性映射；处理 embedding/all-gather 的 rank 特化。当前 `kernel_record` 只返回函数名/参数/geometry/cluster，`replace_arguments` 不更新 section 12。名称相同不能证明二进制/ABI 一致，不能复制 rank 0 hash。生命周期须保持 module/function 至 graph 销毁且 GPU 使用结束。
4. **完整节点语义**：RMSNorm/fused-add 与 softcap 的输入/输出/别名；attention plan/workspace/merge 临时资源；AllReduce 表行与 epoch；event record/wait 身份和依赖；输出张量与 graph pool/allocator/generator。哪些实际存在由全量清单决定，不凭列表假定全部需要。
5. **资源物化与生命周期协议**：`allocate/materialize → initialize/plan → bind → distributed ready → replay → drain/destroy/release`。定义 owner/group/epoch、dtype/layout/view/extent、别名读写、device/context、错误回滚和局部失败传播。初始化完成应可验证，不能用地址相等代替。
6. **兼容与失败闭合**：版本身份覆盖模型、TP、shape、库/编译选项、ABI、执行属性；模板节点/DAG 不兼容时明确拒绝并反馈原因。若 rank 特化会改变拓扑，不继续硬 patch；回到代表性结构分组或显式变体设计，由主 Agent 决策。

## 一次遍历优化的受限范围

- `experiments/gemm_resource_view.cpp:11–41` 在 capture 结束后读取节点与边，要求每一步只有一个 ready 节点；仅保留 kernel/memset，允许首个 event-record，其他节点拒绝。这是已实现但未 GPU 验证的适配器。
- `ordered_nodes` 读取 `CUgraphEdgeData`，但排序与结果没有校验其 port/type 语义；`kernel_record:86–88` 只采集 cluster 属性。`replace_arguments:65–71` 只比较函数名、geometry、cluster 和参数表示。不能据此声称完整执行属性、边语义、函数二进制身份已匹配。
- `experiments/bind_model_gemm_calls.py:79–90` 按参考 call 的节点数切分唯一拓扑序。扩展到 attention/分支/多 stream 时可能无法唯一排序，应明确拒绝并设计显式 call→node provenance；不能改回依赖 CUDA 枚举顺序。
- 局部捕获图的边与最终共享图并非应逐字相同：被抽出的 calls 缺少完整模型其他节点。正确契约应定义调用内部子图及跨调用依赖如何映射，并验证相关执行属性；不能简单比较两个全图后强制相等。
- 验证一次遍历应隔离为“相同六类配方与版本，仅改变节点提取方式”的候选。先模型正确性，再计时；它不是补全全模型绑定的前置设计证明。

## 分阶段验收建议

| 阶段 | Runtime 交付 | CPU 门槛（可在未来授权 CPU 实现后进行） | GPU 门槛（继续暂停） |
| --- | --- | --- | --- |
| R0 依赖审计/契约 | 全节点/字段来源矩阵，合法输入清单，兼容与生命周期定义 | 旧 rank 数据是否进入流程可静态追溯；未知项明确列出，不能直接归为共享 | 无 |
| R1 完整绑定后端 | 空 binding 构建、函数资源注册、非 kernel/output metadata、错误回滚接口 | 合成全节点 fixture；缺资源/错 rank/epoch/dtype/layout/extent/ABI/variant/属性/重复绑定失败；Python/C++ 格式一致；旧路径被禁止时不回退 | 单个受控形状最小模型，验证函数/资源/事件正确性 |
| R2 各提供方集成 | 每类未覆盖算子当前资源生成；attention/通信与 Framework/Integration 对齐 | 配方与覆盖记录 100%（包含辅助元数据），关键资源替换使绑定变化，遗留字段不允许沉默保留 | 先受控最小形状，再目标 64 种形状与完整输出；若一次遍历不适用明确拒绝 |
| R3 独立性证明 | 至少一个非代表 rank 在无旧节点归档/旧绑定输入时完成全模型绑定 | 隔离输入白名单；构建阶段和 LOAD 阶段均审计依赖，不仅检查最终目录无 `.cugraph` | 记录实际 capture/forward API 与文件访问；至少一个 rank 达到架构门槛，再全部非代表 rank 通过 |
| R4 成本与生命周期 | 分阶段计时、绑定资源统计、可重复启动/关闭 | 控制组/候选版本、计时边界和归因固定 | 同机并行墙钟，计入 compile/plan/lowering/IPC/instantiate/readiness；检查稳态及多次重建回收 |

“独立绑定”允许必要的 communicator 初始化和跨 rank ready 协调，不意味着各 rank 可以跳过通信协商。所有目标 rank 共享相同的结构/配方身份，但必须选择自己的合法函数变体与资源。

## 反证、风险与计划复评

- R0 若剩余 opaque 资源没有语义提供方，先解决来源；不要继续增加易覆盖算子制造完成百分比。
- R1/R2 若必须执行完整 model forward 才得到 plan/编译资源/布局，目标尚未达到，应明确该最小依赖并评估专用 prepare 接口，而非将其改名为 prepare/capture-free。
- 允许有界算子 lowering capture 的前提是明确记录范围与实际数量。若把所有模型算子逐形状重新 capture 一遍，只能声称绕过 model forward；架构与性能价值仍须另验，不能把捕获工作换名后报告消除。
- 计数 `full_model_capture_calls=0` 当前是脚本写死的字段（`experiments/bind_model_gemm_calls.py:111–113`），不是监控器证据；最终验收必须加实测 instrumentation 和输入隔离。
- 旧 CPU 测试覆盖 recipe/owner/extent、参数替换/擦除、memset 字段、容器与 checksum，但未证明图/函数资源物化、跨 rank 协同或 GPU 生命周期。现有 `tests/test_direct_template.py` 的“无完整归档”测试明确先生成四 rank 源归档，不能证明源依赖已消除。
- 同一假设两次无新证据失败即停；模板与库 lowering 不兼容时先定位函数/ABI/拓扑/资源哪一项改变，不扩大性能矩阵。无净收益如实记录，再由主 Agent 判断后续架构价值。

## 未完成与下一步

Runtime 设计建议待主 Agent 与 Integration 合并并由 Reviewer 独立检查；本轮没有实现授权。远端 summary、operator provenance、构建身份和实际形状节点清单待后续取证。当前保留既有合格基线与 GPU 暂停。
