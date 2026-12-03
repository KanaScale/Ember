# graph 63 静态 GPU smoke / Performance 结果

- 状态：CPU 脚本与实验计划已准备；GPU 未运行，模型结论未验证。
- 结论：当前只具备可执行受控 smoke 的脚本草案。Framework 已在 decode `capture()` 入口补模型级 `graph63_decode_capture_calls`，脚本核对**startup marker 时点**静态 0、同版本 baseline 每 rank 至少 1；请求后的计数没有再次结构化上报，需结合固定 fork 禁止 lazy capture 的源码审查。归档 trace 存在无法解析的路径或覆盖不足时明确给出 inconclusive；forward、plan 和 workspace finalize 次数仍未独立观测。无共享模板全模型绑定或收益证据。
- 改动：修订 `experiments/graph63_static_prep_smoke.py`；本任务 `experiment-plan.md` 锁定 manifest/patch SHA、隔离 fork 的三个 dirty 文件、合格 Foundry 根、归档目录清单、`open/openat/openat2` 追踪、逐 arm 预约预算与整体请求硬截止。模型路径必须为绝对路径；输出不一致后不启动下一 arm。没有修改固定 fork、manifest、旧 launcher 或服务器。
- 验证：本地 `ast.parse`、CLI、trace/marker 解析 helper 通过；parser 构造样本覆盖 `open`、`openat`、返回 fd 别名、成功相对 open、失败普通 probe、失败 archive-like 路径、PID 下限、未声明 root 的 graph 文件；请求 wrapper 的单调硬截止样本通过。本地 exact SHA 断言通过：manifest `1e731399…ceca2b`、相邻 patch `96b47ffc…3652de8`、109 行归档清单 `ed65a65f…d62df6`。主 Agent 在 h20 做了 **CPU-only** 真实 `strace -yy` 单文件探针：解析出一个声明 root 命中、零 unresolved、28 个无关失败 probe；明确不是 TP4/模型 trace 验证。主 Agent 还报告显式 v2 `PYTHONPATH` 的 source preflight 通过。GPU/模型/计时均未执行。
- 证据：本报告、实验计划、脚本及主 Agent 的 h20 CPU 探针回执；远端模型结果尚不存在。服务器只读核查报告：隔离 SGLang HEAD `b8eab`，合格 Foundry v2 根可显式导入，`strace` 位于 `/usr/bin/strace`。探针仅检验 parser 对一条真实文件访问的处理。
- 契约影响：脚本现在要求 exact manifest/patch/inventory SHA、合格 v2 导入根与 `pythonpath_prefix`；隔离 fork dirty 路径必须恰好是已批准三文件。脚本锁定 `graph63_decode_capture_calls`；forward/plan/workspace 次数仍需明确是否为后续 gate。
- 计划复评：CPU 阶段可继续；GPU 前先完成 patch 集成、独立审查和来源 gate。单次 smoke 只筛选可行性；后续 Graph Template 绑定及净收益成本仍高。
- 独立核验：待 Reviewer 检查脚本、trace 解析、manifest 覆盖与 GPU 原始结果。替代解释包括服务器 dirty overlay 差异、trace 路径遗漏、warmup forward、单次启动缓存与顺序效应。
- 风险、失败尝试与已排除原因：服务器当前默认 Foundry `ops.so` 为旧 `adc1f5…`，脚本拒绝其 import 根和 so。`strace -yy` 解析返回 fd 与原始路径；成功 open 的相对路径缺绝对 fd、trace 不完整直接 inconclusive。失败普通相对路径 probe 只计数，失败归档路径尝试 inconclusive。全局 graph 文件后缀扫描补充 root 清单，但 bind mount alias、运行中消失的链接、无特征的新归档路径、PID 与 rank 对应仍须独立复核。Windows 沙箱不允许创建 symlink，真实模型进程树 trace 尚未验证。
- 未完成 / 下一步：Reviewer 完成对修订脚本、manifest/patch/归档清单与剩余替代解释的独立审查；主 Agent 验收后指定唯一实验负责人再读 GPU scheduler 技能、预约并运行最小 smoke。
- 资源清理：未申请 GPU、未启动服务器或远端作业；无预约需释放。
