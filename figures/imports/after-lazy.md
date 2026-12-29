# 延迟导入之后，哪些工作仍在启动路径上？

[原始视觉依赖链](README.md)解释了未使用功能如何被引入。下面用三个实验区分首次查询触发的全量注册、懒加载索引构建和进程间消息触发的隐式导入。

## 1. 只查 Qwen3，为什么还要尝试导入 291 个模块？

SGLang 1.0.1 已在 `get_model_architecture()` 内部导入注册表。为检验进一步推迟注册是否有效，在全新的 CPU 进程中，先按实际引擎入口导入 Engine，再单独测注册表导入和第一次架构查询。模型名来自真实 Qwen3-32B 配置。三组都调用原生解析函数，均返回 `sglang.srt.models.qwen3.Qwen3ForCausalLM`。

![SGLang 的三个模型注册方案，以及延迟注册后首个查询触发的依赖链](sglang-discovery.png)

- **默认注册。** 注册表导入 1,488.89 ms，查询 0.02 ms。
- **推迟全量注册。** 让注册表沿用自身的待加载状态，导入降至 1.66 ms。第一次查询遇到空表，会枚举模型目录，动态导入每个候选模块，读取 `EntryClass`，耗时 1,525.49 ms。两组都尝试导入 291 个候选模块，其中包括 Whisper、CLIP 和 LLaVA。
- **优先注册原生 Qwen3。** 通过 SGLang 已有外部注册入口指向同一个原生类。查询先命中该类，其他模型保留按需发现能力。两步合计 13.92 ms，新增的模型子模块只有注册表、Qwen2 和 Qwen3。

**关键区别在于查询如何得到答案。** 延迟注册改变了遍历发生的时间。部署时已知模型到实现的映射，才能在这次查询中跳过遍历。Ember 在[适配器声明](../../ember/models/adapter.py#L187)中记录选择，在 LOAD 中按[执行镜像](../../ember/distributed/worker_runtime.py#L340)绑定。另一版 [SGLang + Foundry 的 GPU 对照](../../docs/experiments/2026-12-18-import-attribution.md)显示，离线索引与优先注册合用时 Ready 从 19.225 s 降至 16.659 s。

## 2. 没有导入视觉模型，为何仍会打开它的源码？

`Transformers 包入口 → define_import_structure → create_import_structure_from_path → 递归枚举 models 目录并读取导出声明 → 构造 _LazyModule`

vLLM 0.35.0 对应环境中的 Transformers 5.22.2 已使用懒加载。按[时间线的实际异步入口](../../experiments/startup_fairness.py#L55)导入，Python 打开了 1,647 个不同的模型源码文件。Whisper、LLaVA 和 ViT 的建模文件均被打开，对应模块未进入 sys.modules。只将两个全局导出表改为使用独立进程生成的同版本索引，打开的源码文件降至 18 个，入口导入从 6.858 s 降至 6.415 s。

**去掉引擎，仅请求同一个分词器，现象仍在。** 在 vLLM 环境直接指定 Qwen2Tokenizer，打开的模型源码从 1,647 个降到 3 个，分词器就绪从 1.566 s 降到 1.078 s。在 Ember 当前分词路径与 Transformers 5.19.0 中，文件数从 1,592 降到 3，分词器就绪从 1.620 s 降到 1.165 s。各组对正式 133 条提示词的编码结果摘要相同。预建索引是诊断原型，Ember 目前仍有这项工作，且分词与设备初始化重叠。

## 3. 为什么接收一个版本号会加载 PyTorch？

`Worker 发送 torch.__version__ → TorchVersion 对象带有类型信息 → 接收端反序列化时查找 torch.torch_version.TorchVersion → 执行 torch 包入口`

在 Ember 的 PyTorch 2.14.1 环境中，新接收进程没有显式导入 torch。用 Python 多进程序列化器还原 70 字节的版本对象耗时 1,033 ms，sys.modules 增加 1,132 个名称。发送相同值的普通字符串后，收到 27 字节，反序列化耗时约 4 µs，没有引入模块。Ember 已在 [Worker 回执](../../ember/distributed/worker_runtime.py#L515)中传字符串，[历史 DP4 诊断](../../docs/experiments/2026-12-13-dp-ready.md)也验证控制进程收到 Ready 回执时未加载 torch。

## 如何衔接协同设计

上面的实验分别支持定向注册、预建索引和精简进程协议。进一步要问的是，**即使图已恢复、导入和传输已经并行，为什么还要等到权重可读才能完成初始化？** [精简预热对照](../../docs/experiments/2026-12-14-startup-counterfactual.md)中，同一归档、相同的异步权重传输与图覆盖下，执行三次预热前向和按初始化约定恢复状态的首条正确 32 token 分别在 6.283 s、5.696 s 完成。独立的[预恢复验证](../../docs/experiments/2026-12-15-prepared-image.md)还观察到 TP2 未打开 17 个分片时，每卡已恢复 32 张图。这里改变的是图准备对权重内容的依赖。

[图表矢量版](sglang-discovery.svg) · [CPU 分项数据](after-lazy.csv) · 探针和原始回执在本地及 h20 的 `experiments/results/after-lazy-import-20261224/`。

**适用范围**　CPU 诊断各组一次，隐藏 GPU，复用时间线字节码目录。SGLang 用真实配置的必要字段驱动原生解析，默认与延迟组均忽略两个 Mamba 模块的 CPU 导入错误，291 是直接尝试数，341 包含间接加载及原有模块。源码按打开的不同路径计数，非模块执行量或物理读盘量。索引构建单列在计时外，计时内解析内存中的索引。版本回执只测反序列化。CPU 差值不能直接计入 GPU Ready。历史 GPU 对照中的 2.566 s 来自另一版组合干预，32 token 提前 0.587 s 对应请求峰值多 40 MiB/卡，稳态 1,889.6 → 1,891.9 token/s，同布局的连续区间预留也能达到相近水平。
