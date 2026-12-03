# 实验结果与复现边界

Git 保存已有公开结果、本轮 CPU 测试直接依赖的只读样本，以及最终批量绑定实验的汇总、源码指纹和关键运行回执。新运行目录默认忽略，不将全部日志、候选源码副本、编译产物和 Graph archive 自动提交。私有材料 `docs/reports/` 不发布。

## 当前实现与验证

- 当前 Python 实现在 `ember/`，Framework/Runtime 接缝、CUDA/C++ 构建片段与运行入口在 `experiments/`、`experiments/overlays/`。
- `run_all64_sharedpath_performance.py` 是同二进制、同服务入口的 current/capture 性能对照入口；`graph_multi_current_probe.py` 与 `graph_multi_current_serving.py` 用于多图构建和服务。
- `h20-2026-12-02-batch-current-binding/analysis-summary.json` 汇总全部 23 次候选及对照运行；`local-source-hashes.json` 对应最终实测的 19 份实现。最终候选目录下的 `results/*/summary.json` 保留全 64 图正确性、三对 1s 测量和两对 50ms 精测回执。
- 完整证据包在本地同目录及 h20 保留：`batch-current-binding-evidence-20261202.tar.gz`，11,822,932 字节，SHA256 `d80e13d6fd23e3e5a5330a797922fc7c2e9a9670325d6d0707018830c8514951`。清单记录 1172 个文件，完整包未纳入 Git。

GPU 复现需要记录中固定的 SGLang fork、Foundry overlay/二进制、模型权重和已合格的代表图来源配方，不能仅凭主仓库 HEAD 重建运行环境。完整包中的 `batch-qualified-recipe-20261202/assets/` 提供本轮来源输入；`build_all64_current_sources.py` 是来源配方生成入口。运行前核对来源 manifest 与二进制指纹，按 AGENTS.md 取得有效 GPU 分配。历史目录内的来源样本只用于离线审计/CPU 测试，不能冒充当前 rank 的运行时参数。

## CPU 检查

安装项目 CPU 依赖后，在仓库根目录运行 `python -X utf8 -m unittest discover -s tests -v`。UTF-8 模式避免 Windows 默认 GBK 读取 JSON 的差异。部分模型测试需要 PyTorch/safetensors，native host preflight 测试需要 g++/nm，HTTP 测试需要本机回环网络权限。GPU 实验不会由这些 CPU 测试启动。

SGLang 静态准备测试从 `tests/fixtures/sglang-static-preparation/` 提取固定方法，不依赖工作站的 `experiments/runs/` checkout。样本的来源和许可证随文件保存。其余结果样本保留原始路径与字节，供现有测试及证据引用。
