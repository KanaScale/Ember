# Foundry-vLLM 隔离基线准备（2026-11-28）

h20 原有可编辑安装指向 `/home/kanascale/foundry-vllm/vllm`，提交为 `eed7819a258033030a03e0f56d8fc7543434e1dc`；`vllm/compilation/decorators.py` 有一处未提交的行为修改：仅在设置 `FOUNDRY_LOAD_ALLOW_COMPILE=1` 时允许 LOAD 阶段编译。此前的[同模型 smoke](2026-11-27-h20-vllm-fork-smoke.md)虽未启用 LOAD，仍使用该非干净 checkout。

已从同一提交创建干净的独立 worktree：`/home/kanascale/ember-baselines/vllm-foundry-eed7819`。`git status --short` 无输出；设置 `PYTHONPATH` 指向它时，现有 `foundry-vllm` Python 环境从新 worktree 的 `vllm/__init__.py` 导入，发行版本仍为 `0.1.dev18535+geed7819a2.precompiled`。原 checkout 的未提交修改保持原样。此项是**干净的 Foundry fork 基线准备**，还不是干净的 vLLM 上游基线；fork 的 `origin/main` 已指向另一较新提交，不能假定当前预编译环境与之兼容。

流式测量入口 [`vllm_stream_profile.py`](../../experiments/vllm_stream_profile.py)现在支持 `--stagger-ms 10`，先启动长请求，再延后启动短请求；保存两次协程开始的实际间隔、逐请求 token 更新、TTFT、完成时间，以及实际导入的 vLLM 模块路径。离线输出入口也保存导入路径。两份脚本已上传到 h20，参数解析与隔离路径导入已在无 GPU 条件下检查。后续三轮 GPU 测量、预编译组件补齐过程和结果见[隔离基线记录](2026-11-28-h20-vllm-clean-baseline.md)。

GPU 窗口使用 [`vllm_stream_suite.py`](../../experiments/vllm_stream_suite.py) 对同一 Qwen3-1.7B、51-token 长请求、短请求、8-token 贪心输出、10 ms 错峰运行三组独立进程测量。调用时固定 `PYTHONPATH`，并传 `--expected-module-root /home/kanascale/ember-baselines/vllm-foundry-eed7819`；套件会拒绝从其他路径导入的运行。每轮保存输出、实际到达间隔和启动时间，中途失败也保留已完成的原始文件。该脚本从客户端收到 token 更新时计时，Ember 现有 TTFT 从内部入队时计时；跨框架数据需要明确测量边界，不直接据此判断哪一框架更快。正式的上游 vLLM/SGLang 基线仍需各自隔离版本和兼容环境。
