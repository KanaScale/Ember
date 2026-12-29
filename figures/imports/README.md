# 纯文本启动为何会导入视觉算子？

## 从几处意外的依赖看起

1. **模型配置 → 图像处理配置。** vLLM 导入模型配置时，在模块顶层引用了 `get_image_processor_config`，此时还没读取 Qwen3 的模型类型。
2. **专家备份 → 视觉兼容补丁。** SGLang 的引擎入口引用弹性专家备份管理器。管理器导入模型配置，配置模块又触发了针对图像处理器的兼容补丁。
3. **插值枚举 → 视觉模型。** Transformers 要从 `torchvision.transforms` 取得 `InterpolationMode`。Python 先执行 torchvision 的包入口，连带加载了 ConvNeXt 等模型的定义。
4. **视觉算子 → 编译器。** ConvNeXt 引入算子包，池化模块导入 ROI Align。为了引用 `is_compile_supported`，ROI Align 又触发了 `torch._dynamo` 的加载。

## 两条完整的首次导入路径

![vLLM 从模型配置出发，SGLang 从专家备份管理器出发，两条路径在 Transformers 图像处理工具处汇合，再经 torchvision 和 ROI Align 到达 torch._dynamo。](vision-imports.png)

两条路径在 Transformers 的图像处理模块汇合。**vLLM 首次导入 torchvision 用了 1,008 ms，其中 894 ms 花在 torch._dynamo 上。SGLang 分别用了 864 ms 和 769 ms。** 两个进程在构造引擎前都已加载 177 个 torchvision 模块名。

只推迟一个导入点能解决多少问题？在 vLLM 中，把获取图像处理配置的函数移到实际调用处后，`config.model` 仍通过 `transformers_utils.processor → AutoImageProcessor` 引入 torchvision。首次导入仍用 1,000 ms，模块名仍有 177 个。

Ember 让[协调进程读取模型声明](../../ember/models/adapter.py#L187)，在[收到图像请求时](../../ember/engine/coordinator.py#L464)才加载视觉会话。用同一批 133 条文本提示词单独检查分词路径，协调进程加载了 Transformers，直到编码结束都未载入 torchvision 或 torch。这样，纯文本部署可以先派发 Worker，再并行准备分词器。

[矢量图](vision-imports.svg) · [原始调用栈摘录](traces.csv) · [启动时间线](../timeline/comparison-en.png) · [正式测量](../../docs/experiments/2026-12-24-startup-timeline.md)

**计时范围**　h20，Python 3.12，vLLM 0.35.0、SGLang 1.0.1、Ember `0d2268b5`。各组新进程一次，隐藏 GPU，按正式脚本的直接引擎入口追踪 CPython 首次加载。导入时间包含子依赖，不能重复相加或直接换算为引擎 Ready 收益。图中记录模块加载，未执行视觉推理。探针与完整日志位于本地及 h20 的 `experiments/results/indirect-imports-20261224/`。
