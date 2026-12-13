# Ember 归档与 Foundry 构建身份

## 问题与实现

已使用的两个 Foundry 构建都报告 `0.1.0rc5`，但 Python API、原生库布局和图格式不同。只检查版本字符串不足以阻止把一份 SAVE 交给另一构建 LOAD。

Ember `ember.json` 升到格式 2，保存实际导入位置的 Foundry 根目录 Python 实现、CUDA hook 和原生 extension 的 SHA-256，以及包版本。支持旧版 `ops.*.so` 和新版 `ops.py` / `_loader.py` / `libfoundry_ops.so` 两种布局。文件位置不参与比较，同内容迁移目录仍匹配。原有模型配置、GPU 环境和静态地址校验保留。

`prepare_foundry()` 在导入归档 CUDA binary 及显式初始化 CUDA 前校验构建；`GraphManager` 恢复前再次检查，覆盖直接使用 Engine 的调用者。CLI 的 hook 重新执行仍在 bootstrap 之前，因此不声称 CLI 在检查前完全没有加载运行库。独立调用检查函数不导入 Foundry/Torch，也不需要 GPU。

这是所选 Foundry 运行库文件的身份检查，**不是完整环境锁，也不证明归档未损坏**。没有覆盖驱动、所有第三方依赖、模型文件内容或整个 Python 环境；现有配置检查也不能代替完整内容身份。

## 使用与迁移

- SAVE 使用新目录并写入格式 2；相同构建可独立进程 LOAD。
- 构建不同则明确拒绝，使用匹配构建或新目录重新 SAVE。
- 格式 1 无可信构建身份，当前代码拒绝 LOAD。历史归档保留给原代码/环境重现；不要用当前指纹回填旧归档。
- 非 Ember 的小图实验可显式设置 `require_ember_archive=False`；仅在没有 `ember.json` 时跳过，存在不兼容元数据仍拒绝。
- SGLang TP2/TP4 自己的归档协议不经过该入口，不受此格式迁移影响。

## 验证

首次 SAVE 验收失败于检查器只匹配 `ops*.so`，遗漏新版 `libfoundry_ops.so`。失败目录和日志保留，GPU 自动释放；CPU 核验布局后补齐两种布局测试，使用全新目录重做一次，未覆盖部分归档。

H20、Qwen3-1.7B BF16、FlashInfer 0.7.4、Foundry 8ebf121 下，格式 2 SAVE 与独立 LOAD 均通过：每臂 9 请求、36 token 与 HF 参考完整一致；bucket 1/2/4 实际 replay，15 个可用 KV blocks 全部归还。它是功能验收，不额外提供性能结论。

隐藏 GPU 后直接调用 `prepare_foundry()` 的三个真实负例均提前拒绝：改动指纹、同名旧 rc5、旧格式 1 归档；拒绝点 `sys.modules` 中没有 Torch 或 Foundry，尚未导入归档 CUDA binary。有效归档本体未被改动，篡改负例只复制元数据到新目录。

服务器 CPU 回归共 **76 项，75 通过、1 项跳过**。新增四项检查覆盖两种库布局、路径迁移、同版本文件变化、歧义 extension、缺失/旧格式和拒绝发生在二进制导入前。记录见 [结果目录](../../experiments/results/h20-2026-11-29-runtime-identity/)，实现见 [`persistence.py`](../../ember/graphs/persistence.py) 和 [`test_archive_runtime_identity.py`](../../tests/test_archive_runtime_identity.py)。

GPU 4 claims（北京时间）：失败首次 `c_09a7470f18c44381aad2f31b57b13828` **19:10:50–19:11:10**；通过的第二次 `c_b9f96ab3fdcf40c7b6feaa19d97c061a` **19:16:39–19:17:21**。进程结束、GPU 监测为空后均释放。服务器原始目录为 `experiments/runs/ember-runtime-identity-2026-11-29a` 与 `...29b`。
