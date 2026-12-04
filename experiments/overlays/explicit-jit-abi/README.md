# SGLang JIT 显式调用 ABI 实验

`apply.py` 只接受固定 SGLang `b8eab207` 的三份已核 SHA 源码，必须对隔离副本运行。它给 JIT `LaunchKernel` 加一个线程局部描述模式，并在 QKNorm 的原调用入口调用该模式。描述模式不提交 kernel，不创建 CUDA Graph；函数句柄、几何、完整参数结构来自实际 dispatch。QKNorm 自身用 `offsetof(QKNormParams, ...)` 显式声明四个资源字段及 K 指针偏移。

`EMBER_QKNORM_EXPLICIT_ABI=1` 让 Framework 按调用配方取得当前 rank 的 tensor、函数和资源槽，Runtime 用 `StructuredLaunchDescriptor` 写入当前地址，再进入已有批量 native section 生产。其他算子仍走局部 capture。默认关闭开关。不可将该原型当作 PyTorch `mm`、`copy_` 或 FlashInfer attention 的通用 ABI 出口。

在隔离服务器目录运行：

```sh
python3 experiments/overlays/explicit-jit-abi/apply.py sglang-snapshot
```

固定配置的模型与耗时结果见 [实验报告](../../../docs/experiments/2026-12-03-explicit-jit-abi.md)。
