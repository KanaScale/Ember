# 只部署 Qwen3，需要发现多少模型？

**把注册推迟到首次查询，仍会触发全量扫描。** 在 SGLang 1.0.1 中，提供一条指向原生 Qwen3 的映射，就能让注册表导入和首次查询从 1,488.92 ms 降到 13.92 ms。vLLM 已在注册表中保存这类映射。Ember 进一步在 SAVE 中记录执行计划，让本次 LOAD 的 Worker 能直接绑定执行镜像。

## SGLang 为什么需要执行其他模型的代码

Qwen3-32B 的配置已经给出架构名 `Qwen3ForCausalLM`。SGLang 的 `get_model_architecture` 在函数内部才导入注册表。默认注册表要先执行各个候选模块，读取它们的 `EntryClass`，才能知道哪个模块实现了这个名字。把建表推迟后，第一次判断是否有原生实现时会走下面这条路径。

```text
get_model_architecture(Qwen3ForCausalLM)
└─ is_arch_supported
   ├─ 已有该名字 → resolve_model_cls → 原生 Qwen3ForCausalLM
   └─ 查不到 → get_supported_archs → _load_default_models
              └─ import_model_classes("sglang.srt.models")
                 └─ pkgutil.iter_modules → import_module → 读取 EntryClass
                    ├─ clip / llava / whisper / qwen3_vl / …
                    └─ qwen3 → Qwen3ForCausalLM
```

| 注册策略 | 导入注册表 | 首次查询 | 合计 | 默认目录导入尝试 | 最终模型子模块数 |
|---|---:|---:|---:|---:|---:|
| 默认 | 1,488.89 ms | 0.02 ms | 1,488.92 ms | 291 | 341 |
| 推迟全量注册 | 1.66 ms | 1,525.49 ms | 1,527.15 ms | 291 | 341 |
| 优先注册 Qwen3 | 13.90 ms | 0.02 ms | 13.92 ms | 0 | 13 |

第三组使用已有的 `SGLANG_EXTERNAL_MODEL_PACKAGE`，只导出 `from sglang.srt.models.qwen3 import EntryClass`。原生 Qwen3 复用了 Qwen2 的实现。计时前已有 10 个子模块，第三组只新增 registry、qwen2、qwen3，其他架构仍可回退到默认发现。三组返回同一个类，定向注册比默认少 **1,475.00 ms（99.1%）**，比推迟全量注册少 **1,513.23 ms**。[三组图表](sglang-discovery.png) · [探针](../../experiments/results/after-lazy-import-20261224/registry.py) · [原始输出](../../experiments/results/after-lazy-import-20261224/registry.log)

## Ember 把哪些工作移出了 LOAD

1. 控制进程从配置读出 `model_type=qwen3`，在[适配器声明](../../ember/models/adapter.py#L125)中查得 `Qwen3TPAdapter`，按任务、并行度及算子能力[校验部署](../../ember/models/adapter.py#L271)。这一步无需导入 Qwen3 实现。
2. SAVE 已把逐层算子顺序、权重引用和缓冲区位置写入[执行镜像](../../ember/execution/image.py)。LOAD [核对部署身份并恢复组计划](../../ember/engine/deployment.py#L7)。[Worker 有镜像时](../../ember/distributed/worker_runtime.py#L199)按镜像配置绑定，跳过构造适配器实例和 meta 模型。

| Qwen3-32B TP4，归档 `archive-p17a` | 本次耗时 | 包含关系 |
|---|---:|---|
| 控制端导入引擎 | 29.77 ms | 其中 `ember.models.adapter` 为 0.216 ms |
| 读取并校验部署身份 | 1.868 ms | 其中适配器选择及执行能力校验为 0.0152 ms |
| 校验归档并恢复组计划 | 1.192 ms | 与上一行合计 3.060 ms |
| 已有 GPU 时间线中每个 Worker 读取镜像 | 51.29–51.58 ms | 与 CUDA 初始化重叠。每个 rank 绑定 515 个权重视图，创建 0 个参数对象 |

[CPU 探针和分项数据](../../experiments/results/model-resolution-20261224/ember.log) · [原始时间线](../timeline/stages.csv)中 Ember 的引擎 Ready 为 4.814 s。

**端到端能归因多少？** Ember 原有路径就没有 SGLang 式的全量发现，现有数据无法给出从全量注册改为定向注册的 Ember 自身 Ready 差值。两项最相关的 GPU 对照回答不同问题。

| 对照 | 引擎 Ready | 可以解释的变化 |
|---|---:|---|
| [SGLang + Foundry，版本 3e966530](../../docs/experiments/2026-12-18-import-attribution.md) | 19.225 → 16.659 s | 优先注册与 Transformers 离线索引合用，减少 2.566 s。每 rank 注册表导入 1,109–1,133 → 14–15 ms |
| [Ember 同归档，切换执行镜像](../../docs/experiments/2026-12-15-execution-image.md) | 正序 5.135 → 5.161 s，反序 5.144 → 5.066 s | 最慢 rank 约 168 ms 的 meta 构造消失，设备就绪到存储与 KV 就绪缩短 59 / 81 ms。Ready 一次晚约 25 ms，一次早约 78 ms |

## vLLM 已经做了什么，还有什么开销

vLLM 0.35.0 的 `vllm/model_executor/models/registry.py` 在第 204 行声明 `Qwen3ForCausalLM → (qwen3, Qwen3ForCausalLM)`，第 1676 行把条目包装成 `_LazyRegisteredModel`。注册表有 436 个架构名，入口中的注册表导入约 4.29 ms。实际解析分两步。

```text
Qwen3ForCausalLM → 查静态映射
├─ inspect_model_cls → 检查模块摘要及 modelinfos
│  ├─ 命中 → 读回模型能力
│  └─ 未命中 → 子进程加载目标类 → 提取能力 → 写缓存
└─ resolve_model_cls → import_module("vllm.model_executor.models.qwen3")
                       → getattr(..., "Qwen3ForCausalLM")
```

| 隔离的模型信息缓存 | 能力检查 | 其中子进程调用 | 同一父进程随后首次解析类 |
|---|---:|---:|---:|
| 空目录 | 7,477.88 ms | 7,477.29 ms | 216.34 ms |
| 新进程复用上一组条目 | 0.276 ms | 无 | 208.50 ms |

两组能力检查结束时，父进程均未导入 Qwen3 实现。解析类时注册表仅直接请求 qwen3，模型子模块从 4 个变成 7 个，新增 qwen3、utils、vision。安装版本还有专门的 `fill_model_info_cache` 批量预填接口，本次单模型查询没有调用它。[探针和复现说明](../../experiments/results/model-resolution-20261224/README.md) · [原始输出](../../experiments/results/model-resolution-20261224/vllm.log)

**更接近 SGLang 的现象出现在 Transformers。** vLLM 异步入口引入 Transformers 5.22.2，后者为了构造懒加载导出表，打开 1,647 份不同的模型源码，包括 Whisper、ViT 和 LLaVA。预建同版本导出表后只打开 18 份，入口导入从 6.8582 s 到 6.4153 s，少 443 ms。这里计的是源码打开，三个示例的建模模块均未执行。Ember 的分词路径也仍有这个扫描。[索引对照及分词验证](after-lazy.md) · [入口日志](../../experiments/results/after-lazy-import-20261224/vllm.log)

**论文建议**　用 SGLang 论证推迟全量注册仍会让首次查询承担扫描成本，用 vLLM 作为预先记录架构映射的现成对照。Ember 的协同设计贡献要进一步展示从架构声明到可绑定执行计划的复用。

**测量边界**　CPU 诊断每组一次、独立进程、隐藏 GPU，复用时间线环境和字节码。SGLang 在引擎入口导入后计时，291 是直接尝试数，默认与延迟组各有两个 Mamba 模块在 CPU 上导入失败。vLLM 仅隔离模型信息目录，正式目录已有对应文件，7.478 s 不能加到日常启动时间。离线索引生成在计时外。不同框架的校验、类加载和镜像绑定工作量不同，各 rank 并行耗时及嵌套区间不可相加。GPU 对照来自各自标注的历史版本，未单测 SGLang 1.0.1 只改变注册策略的 Ready。
