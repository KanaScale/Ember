# 模块契约与资源责任

这是当前原生分布式接口导航，不是稳定 SDK。符号以源码为准；更改格式/布局必须同步调用方、测试和归档身份。已暂停的跨 rank 研究接口单独保留在[历史绑定契约](legacy-binding-contracts.md)，退役恢复开关见[阶段归档](../experiments/native-engine-history.md)。

## 稠密算子与图归档

- [Native 混合注意力分流](../../evaluation/02-serving/docs/reproduction.md#azure-lmm-离线实测)通过 `--mixed-fa2-policy split` 启用。沿用已准备的 Native 混合批次与原归档，在图恢复后的 WorkerPreparation 为两个交替使用的槽分别绑定解码计划。每槽独立整数计划，共用串行浮点工作区。解码行数取自 `mixed_decode.tasks`，前缀走 FA2，其余行由 FlashInfer 自动选后端。预填充尾块即使只有一个 token 也留在预填充组。捕获图及外部算子保持原路径。

- [Ember 的 vLLM 算子路径](../../evaluation/02-serving/docs/reproduction.md#azure-lmm-离线实测)在 vLLM FA3 每步调度、切分上限 32 上叠加 `--fa3-query-view` 和 `--decode-reduce-pdl`。两项默认关闭，开关随 SAVE 持久化，LOAD 继承。前者要求 vLLM 算子，QKV 与注意力输出不可重叠。后者要求 SM90 以上（含 SM90）与 `decode_reduce_norm`，仅改变解码归约的启动依赖。算子源码哈希改变后需重新 SAVE。密集弹性 KV 在写时复制时按 token 连续复制 K/V 有效前缀，分离和回收式窗口采用各自布局。

- SAVE 使用 `--operator-backend ember|vllm`，默认 `ember`，沿用既有身份。LOAD 从归档继承选择，显式冲突会拒绝。切换后端须另做 SAVE。
- [Worker 算子绑定](../../ember/execution/vllm_ops.py)只加载核心扩展和 FA3，`EMBER_VLLM_OPS_DIR` 指向安装或解压后的 `vllm/`。未指定时通过发行包元数据定位。协调端和默认路径无需安装 vLLM。两份扩展摘要、注册签名及数据布局进入执行资源契约。执行镜像的图外内核计划 v1 保存四个 cubin，v2 只保存选词的两个。
- Ember 继续拥有权重、页分配、通信、选词和图生命周期。配置里的 `attention=flashinfer` 沿用原有分页资源规划，实际执行查看 `rank_startup[].stages.optimizations.attention` 与 `stages.operator_backend`。FA3 每步写一次固定地址的页表、有效长度和查询偏移，每层共享，补齐行使用负写槽。详见[接入记录](../experiments/2026-12-29-vllm-operators.md)。

## 模型能力声明与请求计量

- [模型入口](../../ember/models/adapter.py)的 `task_capability(model_type, task='generate', tp=1, config=None)` 返回 `family / entry / supported / reason` 及查询参数，`require_task` 用同一原因拒绝不支持的组合。生成、混合文本、向量和重排分别使用 `generate / hybrid / embed / rerank`。执行器延迟导入，张量形状与后端约束在绑定时检查。
- 直接注册现有适配器入口会继承算子声明。外部专家实现声明 `operators={'ffn':'expert','layout':'routed-gqa-v1'}` 并与执行类一致。`startup_like` 仅提示启动策略。[拓扑](../../ember/distributed/topology.py)和[布局](../../ember/distributed/layout.py)按声明规划。别名保留独立归档身份，错误布局的旧归档需要重新 SAVE。
- [HTTP 计量](../../ember/serving/metrics.py)按推理 POST 创建一条记录，结束时结算一次，含流式响应。`/metrics` 的 `ember_v1_*` 总量覆盖原生和兼容入口。新增 `ember_http_completed_total{task,outcome}` 区分 ok、rejected、timeout、cancelled、disconnect 和 error。`errors_total` 包含各类非成功终态。
- 在 `ember_http_` 下，`waits_total{task,reason}` 记首次阻塞或拒绝原因，`prefix_total{task,result}` 和 `cached_tokens_total{task}` 记首次准入的前缀结果。`replica_requests_total` 和 `last_replica_generation` 按实际副本槽位记录，`last_release_number` 记录最近完成请求的数字发布序号。
- [原生生成](../../ember/serving/server.py)、[兼容生成](../../ember/serving/openai.py)及 Python 提交可选顶层非空字符串 `cache_salt`。省略沿用原有共享方式。隔离键与适配器、视觉身份共同决定前缀复用，覆盖合批、DP 路由、设备和主机缓存、持久化前缀、混合状态与动态视觉复用。手工预取和导出时给 `prefetch_kv`、`export_kv` 传相同键，导入沿用票据身份。原始模型 token 不变，指标标签不记录隔离键。

**范围**　隔离键由调用方提供，需由可信服务层决定租户归属。池化任务不复用生成 KV，独立分离部署与外部 MTP 接口未扩展。验证见 [P72–P73](../experiments/2026-12-18-capability-service.md)。

## 专家归并与混合投机

[P69–P70](../experiments/2026-12-18-precision-mixed.md) 沿用模型声明、框架继承原则。

- [规划器](../../ember/execution/planning.py)在 SAVE 时按 INT8 专家声明和 `1 < attention_tp < expert_parallel` 选用延迟残差与 `tp-logical-routes-v1`，持久化 `logical_partitions=attention_tp`。每个路由槽只有一个物理贡献者，FP32 汇集后按逻辑专家分区求和、转换激活精度再相加。LOAD 拒绝缺少该契约的旧嵌套归档，需重新 SAVE。原 TP 与 EP 共组归档继续复用。
- [混合调度](../../ember/sampling/speculation.py)由 `--mixed-speculation` 或 `ParallelConfig(mixed_speculation=True)` 开启，默认关闭，复用原目标图。请求用 `speculative_tokens` 指定草稿上限。先保留普通解码和预填充预算，按请求剩余长度、页内可写空间及投影容量分配草稿。验证行和兼容分块一起前向，仅投影验证行和需要采样的分块末行。有独立执行空间与解码图时并行重放普通贪心行，其余沿原路径推进。
- 查找草稿不消费目标 KV 映射。目标执行前先完成页复制，回复校验后才发布进度。无效验证结果恢复 RNG 并回到原计划，拒绝后缀留在未提交区。每请求的 `speculation` 记录提议、接受、回滚和混合步数，同一步的普通行和预填充块计数在各投机请求中重复，汇总时按步去重。

[P71 混合投机尾段](../experiments/2026-12-18-mixed-tail.md)扩展两个独立选项。默认均关闭。

- `--verification-shape ROWS SEQUENCES` 可重复指定，等价于 `verification_shapes=((8,2),)` 等形状列表。与预填充图一起 SAVE，LOAD 保持声明一致。每个形状单独保存一张输出最终归一化隐藏态的图。仅普通贪心行并行、无附加预填充、确定性验证和形状精确匹配时使用。其他组合继续原路径。各 rank 的 `prefill_graphs.verification_replays` 按形状计数。
- `--mixed-lookahead` 配合 `--mixed-speculation` 和预填充解码重叠使用，可复用旧归档。普通贪心请求在原混合批行数和页内预算下从最近 128 个 token 查找续写。显式投机结束后，仅当剩余请求都参加过该批前瞻、没有新增预填充或待回收的异步结果时继续。退出时清除请求记录。混合期看 `ordinary_bonus`，按步去重。尾段看 `tail_steps` 和 `tail_bonus`。

## 算子继承与并行布局

[P64–P68 实测](../experiments/2026-12-18-layout.md)沿用 [ADR-102](decisions.md#adr-102-模型声明与通用机制继承)。

- [适配器](../../ember/models/adapter.py)的 `register_model` 支持 `operators`。内置入口自动取类声明。扩展类可声明 `layout='dense-gqa-v1'`、`qk_norm='rms'` 和 `residual='bfloat16'`。公共选择器分别判断归并归一化、预填充 QKV 和短解码融合，构建模型时核实实际配置。注册修订号与声明写入归档身份。startup_like 只提供启动特征。
- [头切分](../../ember/weights/projection.py)按连续查询分组返回本地首个 KV 头和整头个数。Q 能按 TP 和 KV 头数整分，KV 与 TP 之一能整除另一方时可切分或复制。混合模型单独校验线性头与 MLP。权重、缓存和 MTP 共用归属，SAVE 保存切片和复制布局。
- 混合任务 SAVE 可用 `--hybrid-context-bucket 512 --max-context 8192`。LOAD 自动读取短桶和页大小。每个[输入包](../../ember/execution/context_packet.py)存五列元数据及每页首槽，预填充共用一个页表。短桶与完整桶共用状态、缓存和图生命周期。
- 混合任务以 `--mode load --task hybrid --tp-size 2 --dp-size 2 --cache-aware-routing` 启动[副本池](../../ember/engine/replica_pool.py)。复用一份 TP 归档，按连续设备分组。每组独立持有队列、KV、递归状态、采样与视觉缓存。路由估算考虑递归快照，最终命中由调度器确定。失败组排空后在原卡重建并执行一次生成探针。
- MoE 用 `--tp-size 2 --ep-size 4` 创建两个连续[注意力组](../../ember/distributed/attention_groups.py)。默认共享行。另选 `--ep-attention-dp` 在 SAVE 固定各组独立解码行，LOAD 可加 `--ep-decode-relay`。组内复制请求和本地接力槽，专家组按组号合并组首提供的行。外层 DP 仍以完整 EP 组为单位。

混合 DP 当前使用 TP2/TP4 的只读 LOAD 归档。短桶需要独立 SAVE。嵌套 TP/EP 采用复制词表和非交错专家，尚不支持分片词表、重排专家或交错 BF16 融合路径。各配置按实测范围使用。

## 图文并行与服务管理

[P60–P63 验收](../experiments/2026-12-18-composition.md)沿用[模型声明与继承](project.md#功能扩展与启动成本)。功能只在相应部署或诊断时载入。

- [图文 TP](../../ember/distributed/visual_group.py) 使用 `--task hybrid --tp-size 2 --vision-cache-mib 1 --vision-token-budget 192 --prefill-chunk-size 32`。SAVE 记录视觉分块的通信工作区行数，LOAD 的分块大小须匹配。TP 纯文本旧归档需要重新 SAVE 才能接视觉。默认 `--vision-placement owner` 仅 rank 0 加载视觉塔，其他 rank 接收元数据，通过已有集合通信取得特征。`replicate` 使用同一归档在每个 rank 编码。请求结束、超时和取消均释放各 rank 的视觉特征引用。视觉预算按请求收取，同轮相同图片只传一份特征。
- [专家流量](../../ember/execution/expert_traffic.py) 由空闲诊断 `expert_profile(ids)` 返回各 rank 的 traffic。每层每个输入 token 按目标 rank 去重。共享输入无需再派发。packed_bytes 是包含 64 位行号的逻辑载荷，pack_restore_ms 不含生成索引、跨卡传输或排队。现有归并和 SAVE 布局保持不变。
- [版本发布](../../ember/engine/releases.py) 先 stage 并 publish 稳定版，再 stage 候选版。`pool.canary(name,10)` 将约 10% 的新请求分配给候选版。Python 传 `route_key`，HTTP 在模型查询和推理请求中传相同 `X-Ember-Route-Key` 固定分组。无键按请求轮转。切换或回退会清除灰度配置。候选不健康时停止新派发，已开始的流不重放。运维调用 `pool.repair(name)` 等待旧请求退出并在原设备重新构建，探针通过才加入可用集合。恢复后按需再次灰度或发布。构建函数和探针要能重复调用，代次为 `名称@序号`，只在本池内唯一。
- [外部前缀](../../ember/cache/external_prefix.py) 的 `FileStore(path,capacity_bytes=160*1024**2)` 对可信 POSIX 本地目录中的已发布条目按最近使用时间回收。开启容量时，同目录所有写入方应统一配置。临时写入空间与已打开的旧文件独立于配额。读策略使用 `prefetch_kv(ids,recompute_ms=68,lead_ms=120)`，两个值分别表示预计可省的重算时间和调用到请求到达的预计间隔，单位为毫秒。外部层在同一副本、同一版本和相同前缀长度上用成功恢复的端到端时间做移动平均。无估计时优先重算，可用无成本参数的显式预取做首个样本。短命中按长度折算，残余读取成本低于可省时间才读取。已在设备命中、文件失效或跳过时返回 0。查看 `host_cache.external` 的 restore_ms、decisions 和 evictions。

## 模型能力继承与混合任务控制

[P55–P59 的实现和实验](../experiments/2026-12-18-inheritance.md)沿用[声明与继承原则](project.md#功能扩展与启动成本)。通用选择放在启动、调度和执行层，模型只处理局部权重、前向计算和状态语义。

- **启动**。混合 TP LOAD 先读配置检查头数，分派 rank 后再装载分词器。Ready 等分词器和所有 rank 都完成。[启动计划](../../ember/execution/startup.py)读取 `EMBER_TOKENIZER_OVERLAP`，显式设为 0 可做串行对照。`execution_stats()` 的 launch 和 ranks[].marks 给出服务器单调时间戳。
- **准入和期限**。混合文本、图文、向量、重排支持 `--max-inflight-requests`、`--max-inflight-tokens`，Python 同名下划线参数，默认 0 关闭对应上限。每次提交按一个请求计，生成按输入长度加最大输出减一收费，向量和重排按全部输入行 token 总和计。等待中按 `priority` 由高到低，同级按提交顺序，范围 0–255。正整数 `timeout_ms` 从准备好输入提交给 Worker 时起计，在调度边界和交付结果时检查。超额返回 429，响应头发出前到期返回 504，已开始的 SSE 在流内报错。执行中的算子不会被强制打断。
- **普通采样**。混合文本 SAVE、LOAD 一致指定 `--task-sampling`，对应 `TextConfig(task_sampling=True)`。图输出契约为 `scores-v1`。支持 `temperature`、`top_k`、`top_p`、`seed`、`logprobs`，运行时按请求选择。沿用原有设备采样器，复制词表头时由 rank 0 选择，同一次迭代的决策再用于下一步。未启用时仍为原贪心图。改变图输出需新 SAVE。
- **分布式 MTP**。混合纯文本可用 `--tp-size 2 --mtp` 对应新 SAVE 目录，LOAD 仍指定同样参数。普通请求和 `speculative_tokens=1` 交错执行。草稿的注意力、MLP、KV 和目标递归状态按局部形状分片，验证桶及回滚槽随归档恢复。TP 多 rank 当前限贪心投机，TP1 仍支持非贪心。常规采样与投机使用各自的显式选项。
- **视觉批处理**。TP1 复用已有视觉归档和 `--vision-token-budget`。同一调度轮按图像摘要共享特征、按实际网格分组，单图投影保持原运算形状。文本在冷编码前推进，解码结果在同轮图像预填充前交付。诊断可分别设置 `EMBER_VISION_BATCH=0`、`EMBER_VISION_TEXT_FIRST=0`。命中次数包含同轮复用，shared 单列同轮共享次数，encoder_calls 统计实际编码调用。

## 混合并行与按需服务

- [混合模型 TP](../../ember/distributed/hybrid_group.py) 使用 `--task hybrid --tp-size 2` 或 `TextConfig(...,tp_size=2)`。SAVE 与 LOAD 指向同一归档根目录，按 `rank_N` 分开持久化。[权重范围](../../ember/weights/hybrid_slices.py)在 SAVE 根据局部头数确定，LOAD 复用。协调进程维护请求与槽位，rank 持有局部 KV、卷积历史和递归矩阵。注意力输出和 MLP 下投影归约，嵌入及词表头复制。
- [图文聊天](../../ember/execution/hybrid_chat.py) 在 TP1 配置 `--vision-cache-mib 1 --vision-token-budget 164`。安装 vision 可选依赖，模型目录提供 `chat_template.jinja`。`/v1/chat/completions` 的 user 内容按顺序传 text 和 image_url 部件，url 使用 PNG、JPEG 或 WebP 的 base64 data URI。模板渲染后与原生 `<image>` 输入共享位置规划和编码缓存。单条超限拒绝，总量超限排队，完成或中止后释放。省略预算时使用最大批量乘上下文长度。
- [ReleasePool](../../ember/engine/releases.py) 用 `stage_resident(name,config,devices,probe)` 或 `stage_replicas(...)` 准备独立设备组。探针接收引擎并返回成功标志。`publish(name)` 切换新请求，`request_engine()` 在解析至最后一次 HTTP 写入期间固定版本。`rollback()` 回上一版，`quarantine(name,reason)` 隔离故障版，`retire(name)` 等待旧请求排空。已派发请求不自动重试，所有代次不可用时 HTTP 返回 503。退出调用 `close()`。
- [外部前缀](../../ember/cache/external_prefix.py) 在空闲的 DistributedEngine 上调用 `enable_host_cache(16,store=FileStore(path),version='r1',staging_mib=256)`，用 `prefetch_kv(ids).result()` 获取已恢复 token 数，0 表示走正常请求路径。重复且超过主机预算的整页和被逐出条目可异步写出。自定义后端实现 `publish(ticket,version)` 和 `read(layout,version,tokens,limit)`，返回就绪 KVTicket 或 None。一个副本同时最多一个外部暂存任务。关闭用 `enable_host_cache(0)`。

**边界**　混合 TP 限 CUDA，头数和中间维度须可整分，已验 TP2。图文只支持贪心和内联图像。代次共存需要互不重叠的设备。持久层沿用 KVLayout 的共享页文本限制，路径仅供可信本地实例使用，模型或适配器语义变化时必须更换不可复用的版本名。省略 version 时使用已绑定的 release_id。文件未加密，可选本地配额与最近使用回收。详见[P51–P54](../experiments/2026-12-18-scale.md)。

## MiniCPM3 与分页 MLA

通过 [MiniCPM3 适配器](../../ember/models/minicpm3.py) 载入本地 `model_type=minicpm3` 的 BF16 权重。A 投影在各 rank 复制，B 投影按头切分，输出投影按输入列切分。旋转使用静态 LongRoPE，词表输出沿用 TP 分片与贪心选词。对于发布的 `pytorch_model.bin`，在仓库根目录执行下面的离线转换，`MODEL` 指向包含配置和分词器的模型目录。目录已有 safetensors 时加 `--verify` 逐张量核验。

```bash
python -m ember.weights.minicpm3 "$MODEL/pytorch_model.bin" --sha256 f4c69dfe493d3b644071e1b3820d68f49bcd6674cd40e71b9e451b8534586613
```

使用已配置的 Foundry 环境，在两个独立进程中使用同一组参数，分别提供 `--mode save` 和 `--mode load`。示例对应 4 卡实测布局。

```bash
export EMBER_NONFUSED_INIT_PLAN=1
common=(--model "$MODEL" --archive "$ARCHIVE" --tp-size 4 --decode-fastpath --weight-packing
        --overlap-weight-loading --pack-tp-buffers --max-batch 64 --max-context 8192
        --block-size 16 --num-blocks 12289 --prefill-chunk-size 512 --prompt "中国的首都是")
EMBER_WEIGHT_INDEX=1 python -m ember "${common[@]}" --mode save --mla-fusion
python -m ember "${common[@]}" --mode load
```

`--mla-fusion` 只在 SAVE 时选择。启用后每步共享旋转角，并把 Q/K 旋转、补零和潜向量写入合为一次逐层调用。新归档在各 rank 保存 `mla_startup.json` 和三个 cubin。LOAD 继承配置，校验设备、布局、源码摘要和二进制校验和，直接绑定预填充所需函数。未启用时按原路径运行。测量使用的传输库、CPU 绑定和全部环境变量见[实验记录](../experiments/2026-12-17-mla.md)。

当前支持固定或弹性 BF16 分页 KV、FlashInfer、分块预填充和静态 LongRoPE。MiniCPM3 不启用 FP8 KV、通用 QKV 融合及依赖该布局的算子资源区。单请求上下文上限和 KV 池总容量独立，示例配置不保证 64 条请求同时达到 8192 token。

## 本机 KV 与多副本服务

使用 [P31–P35](../experiments/2026-12-17-kv-service.md) 时保留已有 LOAD 配置和归档。额外开关默认关闭。单组的传输与主机缓存由 `DistributedEngine` 提供。

```python
ticket = source.export_kv(prompt_ids)
if ticket is not None:
    with ticket:
        restored = target.import_kv(ticket)
target.enable_host_cache(384)
pending = target.prefetch_kv(prompt_ids)
restored_tokens = pending.result()
target.enable_host_cache(0)
```

显式导入、导出和调额要求空闲。导入成功返回 token 数，已驻留返回 0，无法分配返回 None。主机容量 `--host-prefix-mib` 按全组 MiB 计，自动保存已重复命中且至少两页的整页前缀。写回使用独立设备快照与复制流，显式预取返回 Future，所有 rank 完成回填后才发布前缀。

| 双组 LOAD 入口 | 选择方式 |
| --- | --- |
| `DataParallelEngine(cfg, 2, shared_archive=True, cache_aware=True)` | `--dp-size 2 --shared-replica-archive --cache-aware-routing`，按完整页命中、排队工作量与空闲页选组 |
| `SplitServing.from_archive(cfg)` | `--dp-size 2 --split-serving`，一组产生首 token，另一组接续解码 |
| `ReplicaPool(cfg, 2, cache_aware=True)` | `--dp-size 2 --elastic-replicas --cache-aware-routing`，Python 调用 `resize(1)`、`resize(2)` 和 `membership()` |

三个入口在 `ember.distributed` 下分别对应 `dp_engine`、`disaggregated`、`replica_pool`。使用完成后调用 `close()`。分离与弹性入口自动共享单组归档，TP 大小需与归档一致。

[P34 分离部署](../experiments/2026-12-17-split-serving.md) 在两组空闲时绑定，使用期间两组专用。预填充按分块大小回收闲置前缀，解码请求结束即释放私有页。逐条传输按需复用两个注册槽，同尺寸票据完成后可复用，槽忙时使用一次性票据。`report()` 输出复用次数、预填充等待、导出和导入累计秒数。`close()` 等待在途请求完成，释放槽并恢复调用方的调度策略。

[批量交接与解码分流](../experiments/2026-12-17-handoff.md) 默认关闭。严格分离保持逐条传输。分离请求在 Prefill 端持有源页至导出结束，Decode 端只为已接纳请求分配私有页。使用 `SplitServing(prefill, decode, handoff_batch=4)` 可将已排队的多条请求一起提交与交接，注册槽上限为批宽的两倍，按需创建。

在 `--split-serving` 下增加 `--split-decode-assist`，或调用 `SplitServing.from_archive(cfg, assist=True)` 可开启混合执行。当 Decode 组在途请求达到最大批量的一半，且接手后 Prefill 组的本地生成请求数不超过对端，Prefill 组会在本地完成新请求。已接纳的请求不迁移。通过 `report()` 的 `local_requests`、`transfers`、`export_batches` 和 `import_batches` 核对实际路径。分流可能增加首 token 等待时间。

传输用于可信同机、相同模型与页布局、共享页所有权的 FlashInfer 文本组。按 rank 在 `/dev/shm` 留足容量，生产方在导入结束后关闭票据。分离仅支持贪心文本、两组互斥设备和按请求完整预留容量的 Decode。扩缩容限已分配组，故障组的在途请求显式失败，重建失败时隔离该组。

## 弹性 MLA 与物理 KV 上限

沿用上节的模型、TP、分块和原生读取设置，选用新的归档目录。在 SAVE 和 LOAD 的公共参数中增加 `--elastic-kv --device-memory-budget-mib 12000`。LOAD 可另加 `--kv-budget-mib 7800`，直接复用同一份弹性归档。原固定归档保持原有地址布局。

`kv_budget_mib` 对有设备预算的弹性 KV 生效。默认 0 沿用设备预算推导结果。非零时取每卡上限与所有 rank 可用容量的较小值，向下取整到完整映射组。该参数不进入归档身份。下面的例子对应[本轮实测](../experiments/2026-12-17-elastic-mla.md)，在空闲的 `DistributedEngine` 上执行。

```python
reports = engine.set_kv_budget_mib(310)
print(engine.memory_budget["kv_group_limit"])
engine.set_kv_budget_mib()  # 恢复启动上限，实际映射随请求增长
```

收缩会先驱逐可回收前缀，再调整接纳容量与预留上限，等待各 rank 完成释放。恢复时不重建图。仅需一次性释放前缀时仍可调用 `trim_kv_cache()`。活动请求期间拒绝调整，不与固定 `load_kv_groups` 合用。上限至少容纳填充组，单请求需能装入扣除保留页后的物理容量。设备预算按 CUDA 可用量推导，另给整卡开销及请求临时分配留余量。

## 按能力继承启动优化

[分阶段测量](../experiments/2026-12-17-portable-startup.md) 所用 SAVE 参数见上节。为 LOAD 设置 `EMBER_WEIGHT_TRANSFER_LIBRARY` 指向本机匹配的 `libember_transfer-v2.so`，可在 Torch 导入前启动原生读取器。适配器声明写在 [adapter.py](../../ember/models/adapter.py)，解析入口是 [StartupArtifacts.resolve](../../ember/execution/startup.py)。

- 隐藏层使用连续 BF16 RMSNorm 且归一化语义相同的适配器声明 `standalone_hidden_norm`。SAVE 导出对应宽度的精确实现，LOAD 校验并直接绑定。
- `image_family='split-mla-v1'` 表示投影、残差、缩放、词表和别名语义与 [SplitImage](../../ember/execution/split_image.py) 一致。SAVE 从真实模块提取操作数，LOAD 可按布局构造张量视图。设置 `EMBER_EXECUTION_IMAGE=0` 可关闭镜像。原生读取依赖本机库、预计算索引和直接写入权重根存储的条件。
- `serial_prefill` 为固定 KV、串行分页注意力提供预填充图。SAVE 按分块、页大小、最大批宽生成形状并保存 InitPlan。LOAD 从归档恢复，运行期更新页表，在独立保留页内最多补一页，采样仅消费实际输出行。形状或规划布局不匹配时走图外执行。SAVE 设置 `EMBER_PREFILL_INIT_PLAN=0` 可关闭这项能力。
- 同构新模型可继承已有适配器，或调用 `register_model(model_type, entry, revision=revision, startup_like='minicpm3')` 声明沿用整套语义。扩展实现只在 Worker 导入。不同计算语义必须分别声明能力并提供相应的算子与布局绑定。声明不能替代整模型 GPU 校验。

## 混合文本生成、向量与重排

[本轮验证](../experiments/2026-12-17-text-tasks.md)使用现有 CLI，显式选择任务。普通生成沿用默认 `--task generate`。以下命令在 h20 的 Ember 根目录执行，GPU 运行前按项目约定取得分配并设置 `CUDA_VISIBLE_DEVICES`。

```bash
export M=/data/nvme2/kanascale/models
export B=/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python
export PYTHONPATH=$PWD:$PWD/experiments/runs/restore-native-pipeline-20261204/runtime-v4
export LD_LIBRARY_PATH=/home/kanascale/envs/foundry-native-deps/lib
A=$PWD/experiments/runs/text-tasks-20261217/v3
common=(--mode load --max-batch 4 --max-context 128)
# 每条命令分别启动一个服务
"$B" -m ember "${common[@]}" --task hybrid --model "$M/Qwen3.5-0.8B" --archive "$PWD/experiments/runs/text-tasks-20261217/batch2/hybrid/archive" --block-size 4 --num-blocks 129 --prefill-chunk-size 16 --port 8000
"$B" -m ember "${common[@]}" --task embed --model "$M/Qwen3-Embedding-0.6B" --archive "$A/embed/archive" --port 8001
"$B" -m ember "${common[@]}" --task rerank --model "$M/Qwen3-Reranker-0.6B" --archive "$A/rerank/archive" --port 8002
```

换模型或改变归档形状时用新目录和 `--mode save` 启动一次，结束进程后改用 `--mode load`。CPU 走 `--task-device cpu --mode eager`。HTTP 示例使用 JSON 请求体。

```bash
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{"prompt":"The capital of France is","max_tokens":4,"temperature":0}'
curl -s http://127.0.0.1:8001/v1/embeddings -H 'Content-Type: application/json' -d '{"input":["法国首都","巴黎"]}'
curl -s http://127.0.0.1:8002/v1/rerank -H 'Content-Type: application/json' -d '{"query":"法国首都是哪里？","documents":["伦敦","巴黎"],"top_n":1,"return_documents":true}'
```

| 任务 | 输入与结果 | 资源归属 |
| --- | --- | --- |
| hybrid | 已格式化文本，贪心生成。支持 `/generate`、`/generate_stream` 和 `/v1/completions` | 全注意力层分页，线性层占独立状态槽和有界快照。分块预填充图和批量解码图按实际 token 数或请求数选择 |
| embed | 单文本、多文本、单行或多行 token ID。返回原索引、L2 单位向量和 token 用量 | 按有效长度选行，右侧填充。仅预填充图 |
| rerank | 文本 query 和字符串列表 documents。支持 instruction、top_n、truncate 和 return_documents。返回原索引与 yes 概率，分数相同时按原顺序 | 保留判断模板和尾部，默认右截断文档，设 truncate=false 时超长报错。仅投影 no、yes 两行 |

[服务线程](../../ember/distributed/text_worker.py)独占模型、图和可变状态。向量与打分请求按行交错合批，按原输入顺序归并，断开连接后取消余下工作。[任务协议](../../ember/execution/text_protocol.py)与[执行计划](../../ember/execution/text_execution.py)按需导入。SAVE 固定输出类型、标签、容量、权重身份和缓冲区，LOAD 验证同一配置，恢复初始化与图。`/stats` 可检查资源、合批、捕获和重放次数。

### 动态图文服务

[实测与证据](../experiments/2026-12-17-hybrid-vision.md)使用 Qwen3.5-0.8B 的完整权重。服务沿用上方的环境变量。新归档按最大批宽和分块上限选择解码及预填充形状。旧 v3 归档保留逐行解码语义。

```bash
"$B" -m ember --task hybrid --model "$M/Qwen3.5-0.8B" --mode load \
  --archive "$PWD/experiments/runs/text-tasks-20261217/vision2/vision/archive" \
  --max-batch 4 --max-context 256 --block-size 4 --num-blocks 257 \
  --prefill-chunk-size 32 --vision-cache-mib 1 --port 8003
```

`--vision-cache-mib` 未指定时跳过视觉塔和缓存。指定 0 仅启用图像编码，正值限制 LRU 中已编码特征的字节数。缓存按部署隔离，按图像内容复用。请求使用期间保留自己的特征引用，显存上限另计权重与在途请求。HTTP 使用 `/generate` 或 `/generate_stream`，每张图对应一个 `<image>` 占位符和 `images` 数组中一个 Base64 字符串。命令行单次请求可重复指定 `--image`。

```python
import base64, json
from pathlib import Path
from urllib.request import Request, urlopen

files = ['experiments/runs/precision-20261216/pictures/red.png',
         'experiments/runs/features-20261216/blue.png']
prompt = ('<|im_start|>user\n<image><image>What is the main color of the first image? '
          'Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
body = dict(prompt=prompt, max_new_tokens=4,
            images=[base64.b64encode(Path(p).read_bytes()).decode() for p in files])
req = Request('http://127.0.0.1:8003/generate', data=json.dumps(body).encode(),
              headers={'Content-Type': 'application/json'})
print(json.load(urlopen(req)))
```

视觉分块按实际网格计算，图像范围和特征地址不写入图。图文预填充走动态图执行，解码图分别读取绝对页位置和旋转位置。按图像内容、出现顺序和位置隔离 KV 与递归快照。图像占用和文本、生成总长度共同受 `--max-context` 约束。

向量和重排限 TP1，混合纯文本与图文已验 TP1、TP2。单任务部署。混合文本默认贪心，聊天模板、普通采样和 MTP 见[任务控制](#模型能力继承与混合任务控制)。向量接口只返回浮点数组。重排模板适配已验证的 Qwen3 Reranker。上述归档与本次 h20 运行时、模型和捕获参数配套。

## 滑窗回收与递归状态

P36 使用 `--reclaim-windows` 或 `ParallelConfig(reclaim_windows=True)`。SAVE 把层组、窗口、对齐粒度与绝对页布局写入 `execution_resources.contracts.kv_residency` v6。LOAD 继承选择并校验几何。执行期间[调度器](../../ember/cache/window_schedule.py)保护活跃窗口和复制源，[物理映射](../../ember/cache/window_memory.py)保留原虚拟地址，将过期分组映射到共享只读零页。新写入恢复私有页，旧前缀仅在所需后缀仍有效时命中。

P37 用 [RecurrentPlan](../../ember/cache/recurrent.py) 描述本 rank 的线性层号、头形状、卷积历史、FP32 递归矩阵、请求槽和检查点容量。资源合同只保存布局。新请求清零或复制精确前缀快照，最后一层更新完成后推进位置。[同步调度](../../ember/scheduling/recurrent.py)按 KV 与快照共同可恢复的位置命中，抢占重排、取消或完成时释放槽。P38 的 [Qwen35Text](../../ember/models/qwen3_5.py) 按请求执行文本分块，全注意力层使用紧凑 KV 层号，线性层按原层号绑定状态。

[CPU 设计](../experiments/2026-12-17-window-state.md)和[GPU 实测](../experiments/2026-12-17-hybrid-vision.md)均已记录。P36 默认关闭，旧归档沿用原布局。开启时要求预算内弹性共享页、有效滑窗配置，不支持完整历史的跨引擎 KV 票据。P37–P38 后续接入的单卡图和服务见[混合文本生成、向量与重排](#混合文本生成向量与重排)。

## 低精度执行与分层注意力

以下参数用于分布式 Worker。SAVE 时确定算子和缓存布局，LOAD 省略参数时从 `complete.json` 继承。未选用的新字段不改变普通归档身份。切换已捕获的算子、存储精度或窗口需要新 SAVE。

| 选项 | 语义 |
| --- | --- |
| `--w8a8` | 准备好的 FP8 或 INT8 分组权重配合逐行、逐组的同格式激活量化。BF16 输入输出，权重分组宽度为 32、64 或 128。 |
| `--kv-dtype fp8` | KV 以 E4M3FN 存储，缩放为 1，查询和算子输出仍为 BF16。未指定时新归档使用计算精度。 |
| `--attention-windows 1024` | 全部层使用含当前 token 的 1024-token 窗口。可逐层传入整数，0 表示全局。省略时沿用稠密模型的 `layer_types`、`sliding_window` 和 `use_sliding_window` 声明。 |

Python 对应 `ParallelConfig(**opts, w8a8=True, kv_dtype='fp8', attention_windows=(0,1024)*32)`，其中 `opts` 提供原有模型和运行配置，窗口示例仅适用于 64 层。每个 rank 的 `stages` 记录 `w8a8`、`kv_storage`、`attention_groups` 等实际选择。实现见[投影](../../ember/models/w8a8_kernel.py)、[分层规划](../../ember/cache/layer_attention.py)与[潜向量 KV](../../ember/cache/latent.py)。

[P20–P22](../experiments/2026-12-17-precision-plan.md) 的 FP8 KV 限已核验的 FlashInfer Tensor Core 路径，未校准缩放。窗口覆盖会改变长上下文输出，当前保留全量页并禁用只更新单份调度表的 Live KV 快捷路径，不与固定 mixed backbone 桶合用。MLA 由调用方提供投影和旋转后的输入，P22 完成算子验证，P23–P25 的 MiniCPM3 接入见上文。

## 请求优先级与过载控制

```python
from ember.distributed.config import ParallelConfig
from ember.engine.coordinator import DistributedEngine

config = ParallelConfig(model=model_dir, max_inflight_requests=64, max_inflight_tokens=65536)
engine = DistributedEngine(config, lora_adapters={"a": prepared_a, "b": prepared_b})
try:
    futures = engine.submit_many(["Hi"] * 3, 32, priority=[0, 5, 5], adapter=[None, "a", "b"])
    replies = [f.result() for f in futures]
    stats = engine.execution_stats()["admission"]
finally:
    engine.close()
```

- `priority` 取 0–255 的整数，默认 0。等待请求按高优先级优先，同级先进先出。已在执行的请求继续运行。高优先级同样受限额约束。
- `--max-inflight-requests` 和 `--max-inflight-tokens` 分别限制每副本排队及执行中的请求数和预计 KV token 数。0 关闭对应限制。按输入长度加最大输出长度减一计费，不扣除前缀命中。单副本整批申请，DP 分发失败时中止已提交的同批请求。完成、异常、超时或取消均归还额度。
- 超额提交抛出 `BlockingIOError`，HTTP 返回 429。v1 拒绝次数见 `ember_v1_rejected_total`，引擎的 `admission` 记录限额、在途和被拒请求数。HTTP 文本接口在请求顶层传 `priority` 和 `adapter`，v1 接口可直接指定 `sampling_backend`，原生 `/generate` 在 `sampling` 对象中设置采样参数。
- [实测与边界](../experiments/2026-12-17-service-extensions.md)。优先级作用于副本内的等待队列。持续高优先级流量可能延后普通请求。

## 请求取消与超时

```python
future = engine.submit_generation("Explain KV caching.", 256, timeout_ms=3000)
request_id = future.request_id
future.abort()  # 请求方提前离开时调用
```

- 分布式引擎和 DP 副本的生成 Future 支持 `abort()`。调度器接收前后均可重复调用。提交方通过 `result()` 观察终态。取消生效时抛出 `concurrent.futures.CancelledError`，已完成的结果保留。`cancel()` 仍遵循标准 Future 语义。Python 流式调用提前退出时显式调用迭代器的 `close()`。
- `generate`、`submit_generation` 和 `submit_images` 接受正整数 `timeout_ms`。分布式引擎的 `submit_many` 和 `submit_token_ids` 还支持整批使用同一时限。计时从引擎提交开始，包含排队。调度线程在迭代边界处理到期请求，已派发工作收完后回收。到期抛出 `TimeoutError`。单独使用 `future.result(timeout=...)` 只限制调用方等待时间。
- 分布式 HTTP 的 `/generate`、`/generate_stream` 和两种 v1 completion 接口可在 JSON 顶层传 `timeout_ms`。非流式超时返回 504，已发送响应头的 SSE 发送错误事件后结束。等待首个输出时每 100 ms 检查连接，断连向所属副本提交取消。`/metrics` 新增 `ember_v1_timeouts_total` 和 `ember_v1_disconnects_total`。
- 调度线程释放请求私有页和槽位，合法共享前缀按原策略缓存。空闲时 `trim_kv_cache()` 可清空前缀、归还空闲物理映射。详见[验收](../experiments/2026-12-17-request-control.md)。

## 文本采样与约束

[采样](../../ember/sampling/sampler.py) · [词表投影](../../ember/execution/score_rows.py) · [约束](../../ember/sampling/constraints.py) · [投机解码](../../ember/sampling/speculation.py) · [验收](../experiments/2026-12-17-service-stages.md)

```python
reply = engine.generate(prompt, 64, temperature=0.8, top_p=0.95, top_k=40,
                        seed=7, logprobs=3, stop=["\n\n"], min_tokens=2)
future = engine.submit_generation(prompt, 32, regex="[A-Z]{3}[0-9]{2}")
answer = future.result()
obj = engine.generate(prompt, 64, json_schema={
    "type": "object", "properties": {"city": {"type": "string"}},
    "required": ["city"], "additionalProperties": False})
```

- [设备采样](../../ember/sampling/device.py)默认 `sampling_backend="auto"`。温度大于零时，普通温度、top-k、top-p、logit_bias、最短长度与停止条件支持设备选择。控制端按请求产生随机数，Worker 复用 TP 对称缓冲区分块合并词表，由 rank 0 在 GPU 上选 token。显式 `cpu` 走全分数路径。带惩罚或词表超出 FP32 精确 ID 范围时，自动模式保留 CPU 选择，显式 `gpu` 拒绝不支持的组合。
- [分数图](../experiments/2026-12-17-scored-decode.md)使用共享注意力、BF16 算子资源和分片词表头。在现有分布式 SAVE 参数中加 `--score-graph`，或传 `ParallelConfig(score_graph=True, ...)`。LOAD 从归档自动识别。词表投影写入[共享缓冲区](../../ember/execution/score_buffer.py)，原有图继续输出贪心 ID。全行采样的解码批可在下次重放前读取本地分数。查看 `rank_startup[].stages.score_buffer` 和 `rank_final[].score_replays`。未使用该归档时，沿用图外打分路径。
- 分数图部署可在 GPU 上返回 `logprobs` 和最多 20 个候选，使用 FP64 归一化和 FP32 回传。XGrammar 在控制端按请求推进状态，仅向 rank 0 发送稀疏合法 ID 或压缩位图。支持同时指定约束、温度和 Logprobs。`sampling_backend="cpu"` 可作为选择对照。
- 普通文本调用沿用贪心图与 token 流水。附带采样参数时，调度器沿用原 KV 页与抢占机制，按本次实际产生 token 的行选择投影路径。无适配器的纯贪心子批复用原执行路径。混批共享一次投影，CPU 选择行回传完整分数，普通贪心行每个词表分片只返回最高分和全局 token ID，同分选较小 ID。CPU 路径在控制端应用 `logit_bias`、重复惩罚、频率及出现惩罚、温度，再做 top-k 和 top-p 截断。返回的是截断前经处理分布的对数概率，最多列出 20 个候选。温度 0 取最大值。`stop_token_ids` 和 `stop` 分别按 token 及解码后的文本停止，`text` 去除命中的停止串，`token_ids` 留下实际生成记录。
- `pip install '.[structured]'` 启用可选依赖。每次选择 `regex`、`grammar`（EBNF）、`json_schema` 或 `tools` 之一。首次使用才构建词表索引和编译器，每条请求各持有 matcher。结构输出用 `complete` 表示是否完成，到达长度限制可能返回部分文本。工具接受函数名和参数 schema，可指定名称、`required` 或 `auto`。校验成功才返回结构化调用，应用方负责实际执行工具。

## 流式响应、量化专家与版本切换

[流式输出](../../ember/serving/stream.py)使用每请求 8 项累计快照队列，写满时合并旧快照，保留最终结果。支持 DecodeStream 的分词器仅消费新增 token。/metrics 的 `ember_v1_` 前缀下，`queue_seconds` 从提交到准入，`first_token_seconds` 到生产首 token，`tpot_seconds` 按每请求首尾生产间隔计算，`stream_write_seconds` 记录每次事件写出。客户端首个非空文本另计。写超时 5 秒，断开后取消在途请求。

`python -m ember.weights.quantize_experts SOURCE NEW_DIR` 离线转换 Qwen3 MoE 专家并输出 `expert-plan.json`。配置中的 `ember_experts` 选择[稀疏算子](../../ember/models/int8_experts.py)，专家使用偏置 128 的 uint8 与逐输出行 BF16 比例，其余权重沿用原布局。转换后重新 SAVE。当前与 BF16 fused MoE 互斥。

[多副本版本切换](../../ember/weights/adapter_versions.py)使用 `prepare_layout` 预留备用槽。初始化只传当前服务的别名。调用 `DataParallelEngine.replace_adapter(alias, directory)` 在各副本写入新槽，摘要和槽号一致后发布。已派发请求持有旧物理名，完成后用 `collect_adapters()` 或下一次变更回收。通过 `execution_stats()['adapter_versions']` 检查别名、在途计数、待回收版本和修订号。INT8 底座需从相同量化目录绑定适配器，仅支持按请求叠加。

## 投机解码

```python
result = engine.generate(prompt, 32, speculative_tokens=4)
from ember.sampling.speculation import DraftModel
draft = DraftModel(draft_directory)  # CPU Qwen3，分词器须相同
result = engine.generate(prompt, 32, draft_model=draft, speculative_tokens=4)
```

默认按最长重复后缀查找候选。[多请求查找](../../ember/sampling/draft_lookup.py)在 rank 0 的 GPU 上比较各行历史，等长匹配选最近出现的位置。单请求仍使用 CPU 查找。可选独立草稿模型共享权重，每个请求保留独立草稿 KV。

同批全为投机请求且无待执行预填充时，[批量验证](../../ember/sampling/speculation.py)在请求各自的私有页内准备提案，并限制总验证行数。目标模型一次分块预填充验证多条请求，只发布匹配前缀和首个修正或奖励 token。各行独立处理 EOS、拒绝和长度上限。页尾或无候选时回到单步解码。结果的 `speculation` 记录 `proposed`、`accepted`、`verifications`，发生 GPU 查找或目标验证时另记 `gpu_lookups`、`max_verify_batch`。支持贪心及 `temperature`、`top_k`、`top_p`、`seed`。非贪心按请求在协调器合并各 rank 词表分片，按 [p/q 接受概率和正残差](../../ember/sampling/rejection.py) 校正。查表草稿视为点分布。验证返回损坏时恢复随机状态，保留页复制责任并回退到普通单步，计入 `rollbacks`。

Qwen3.5 需在 SAVE 与 LOAD 两端同时使用 `--task hybrid --mtp` 或 `TextConfig(..., task='hybrid', mtp=True)`，批宽、上下文和缓存参数须一致。CLI 单条提示自动投机。Python `submit_generation` 与 HTTP `/v1/completions` 传 `speculative_tokens=1` 才启用，TP1 投机请求可带温度、种子、top-k 和 top-p。图像请求独立处理。查看 `/stats` 的 `capabilities`、`graph_keys`、`buckets` 和 `mtp` 核对选择、重放、占槽与校正耗时。

[批量 MTP](../../ember/models/mtp.py) 每轮推进一次验证，普通请求由原递归调度器推进。旧 v1 归档单验证槽，v2 多槽，v3 另含预填充图。新 SAVE 采用 v3，LOAD 不补捕获。按行隔离 KV、卷积历史和递归矩阵，拒绝时恢复首位置后的状态。非贪心在 GPU 上校正，目标验证走 eager。关闭 MTP 时不加载草稿权重或预留验证槽。见 [P46–P50](../experiments/2026-12-18-continuous.md)。

## 专家负载和静态放置

`DistributedEngine.expert_profile(token_ids)` 在空闲时按需启用[诊断](../../ember/execution/expert_trace.py)，清空前缀缓存。适用于共享行、分块且图外执行预填充的 Qwen3 MoE。按 rank 返回每层路由计数、计算与归并 CUDA event 时间及归并输入字节。相同行的逻辑计数在各 rank 重复，取一份统计。

默认连续切分。[实验脚本](../../experiments/extension_ep.py)仅在候选 SAVE 设置 `EMBER_EXPERIMENTAL_EXPERT_PROFILE` 指向校准 JSON。仅用于共享注意力行的 INT8 专家，要求模型配置和各层直方图匹配。映射、归并方式与通信容量进入 GroupPlan，LOAD 从归档恢复，不依赖校准文件。重排使用按路由归并，当前性能较差，仅保留显式实验。

## 模型注册和注意力选择

部署进程先调用 `ember.models.adapter.register_model("my_dense", "my_package.model:Adapter", revision="1")`，再创建 `ParallelConfig`。已安装的受信任类须继承 `DenseTPAdapter` 并实现对应模型结构和权重接口。控制端仅分发匹配条目，Worker 按需导入。修改实现时更新 revision，重新 SAVE。模型配置文件不能提供可执行导入路径。

`--attention auto` 或 `ParallelConfig(attention="auto", ...)` 在 SAVE 或普通启动时依据 dtype、头几何、并行度和已安装依赖选择 FlashInfer 或 Torch。在 LOAD 时从已保存的配置读取后端。具体 attention profile 仍由原有的能力判断和归档校验约束。默认入口与旧归档兼容。可通过 `execution_stats()` 核对 `attention_backend`、`attention_profile` 和 `model_adapter`。

## HTTP 文本服务

[兼容接口](../../ember/serving/openai.py)随分布式 HTTP 入口启用，保留 `/generate`、`/generate_stream`。在 `/generate` 使用可选 `sampling` 对象传入文本采样参数。`/v1/models` 返回部署目录名。聊天使用本地分词器的模板，默认关闭思考，支持 `enable_thinking`。未设温度的常规请求为贪心。示例中的端口应与启动配置一致。

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-32B","messages":[{"role":"user","content":"介绍张量并行"}],"max_tokens":64,"stream":true}'
```

`/v1/completions` 和 `/v1/chat/completions` 提供单输入、单候选、JSON 或 SSE、用量、Logprobs 与结构输出。工具调用在校验后发送。携带 Logprobs 或自定义停止 token 的流式请求在结果完整时一起发出文本。`/metrics` 提供 v1 请求、错误、在途、输入输出 token、请求累计耗时和首 token 累计耗时。Qwen3.5 图文可使用聊天入口，其他图文使用原生接口。

作用范围为已验证的 TP4 文本路径。分布式副本共用同一接口，私有注意力行的 EP 请求未接入自定义采样。采样传输、约束编译和草稿模型均有额外成本。外部模型注册验证限于 CPU，兼容接口只覆盖上述子集。不要把普通文本 C64 归给开启新功能的请求。

## 量化部署

[离线转换](../../ember/weights/quantize.py) · [投影执行](../../ember/models/weight_only.py) · [设备算子](../../ember/models/weight_only_kernel.py) · [验收](../experiments/2026-12-16-quantization-vision.md)

```bash
CUDA_VISIBLE_DEVICES="" python -m ember.weights.quantize \
  --model "$BASE" --output "$NEW_MODEL" --format int4 --group-size 128
```

- 输入为本地 Qwen3 Dense 或 Llama safetensors。对浮点投影用 `int4`、`int8` 或 `fp8`。对已有 4 位 AWQ GEMM 或顺序 GPTQ / GPTQ v2 用 `awq`、`gptq`，从原配置读取组宽，重排已有编码和零点。导出嵌入、词表头、归一化与偏置沿用原值。保存到新目录，使用该目录作为 `--model`，另建 SAVE，随后使用匹配的 LOAD。
- `ember-weight-only-v1` 将 7 种注意力和 MLP 投影规范到按输入维分组的无符号字节、BF16 比例及可选零点。INT4 每字节低半字节在前，INT8 以 128 为中心，FP8 为 E4M3FN。合并 QKV 和 gate/up 时同时合并比例，行并行按列及对应的整组切片。归档身份包含量化元数据。整数布局沿用 `grouped-split-k-v2`，FP8 使用 `fp8-split-k-v1`，升级需重做 FP8 SAVE。原生索引按实际元素字节计算。
- CUDA 上整组对齐 32 列时，整数投影直接解包并计算。小批量按本地形状拆分 K，FP32 固定归约后写回。长 prefill 使用完整 K。在 SM 8.9 及以上 CUDA 设备上，组宽为 32 的倍数时 FP8 E4M3FN 也在同一投影内解码并缩放，以 BF16 激活计算。CPU、较早架构上的 FP8 和不满足分块条件的组宽逐投影解码后调用线性层。启用时沿用已有激活区、通信缓冲、Restore 与调度入口。

## 图文输入

[模型拆分](../../ember/weights/vision.py) · [独立 CPU 编码](../../ember/multimodal/encoder.py) · [视觉输入行](../../ember/models/visual_tokens.py) · [CPU 对照](../../tests/test_vision.py)

```bash
CUDA_VISIBLE_DEVICES="" python -m ember.weights.vision \
  --model "$LLAVA" --output "$VLM" --bf16 --max-images 4
# 部署时先在相同配置完成 SAVE，再加载对应的图文归档
python -m ember --model "$VLM" --mode load --archive "$VLM_ARCHIVE" \
  --tp-size 4 --max-context 2048 --num-blocks 1025 --prompt 'USER: <image> What color is it? ASSISTANT:' --image "$PNG"
```

- 安装可选依赖 `.[vision]` 后使用本地 LLaVA 格式，固定分辨率 RGB CLIP、单层特征与两层投影。离线提取视觉塔所需层和投影，在语言模型配置中保存容量、隐藏宽度和编码器摘要。视觉端在首次图文请求时启动独立 CPU 进程，退出引擎时关闭。`--bf16` 在拆分时转换语言端以供原生权重索引使用，保留视觉端原权重。若需叠加量化，先拆分图文，再转换语言投影。
- Python 的 `engine.generate_images(prompt, [image_bytes], max_new_tokens)` 接收编码后的本地图像字节。命令行按顺序重复 `--image`。HTTP 的 `/generate` 和 `/generate_stream` 接受额外的 `images` 数组，元素为原始图像文件的 Base64 字符串。每幅图对应一个 `<image>`，展开后计入上下文长度。
- 视觉行在词表外，语言模型输出词表保持不变。Worker 只接收投影后的特征，复用图内固定地址和正常 prefill、decode。每个副本以 `--max-images` 限制在途图片总数，默认 1。每条请求独占连续图像槽，完成、取消或提交失败后归还，抢占期间继续持有。切换前清除可复用前缀，保留活跃请求持有的 KV 页。所有 rank 写入对应偏移后才接纳。普通 token 接口不能引用视觉行。没有足够连续槽时，HTTP 返回 429。
- `EMBER_VISION_THREADS` 控制单个 CPU 编码进程的线程数，默认 4，不超过可用 CPU 数量。按服务的 CPU 预算选择。改变线程数可复用同一归档。

[整模型 GPU 验证](../experiments/2026-12-17-precision-llava.md)覆盖 Qwen3-32B TP4 INT4、INT8、FP8 及 AWQ GEMM 和顺序 GPTQ 的格式往返，并用预训练 LLaVA-1.5-7B TP4 跑通四路图文输入。组宽必须整除相应的本地输入轴。非连续 GPTQ 分组仍未接入。INT8 底座按请求叠加 LoRA 与 INT8 专家见[新增布局](#流式响应量化专家与版本切换)。两条新路径均不使用直接读取纯 BF16 矩阵的执行镜像与固定混合主干，量化布局不能使用单一 dtype 的权重包。启用前核对配置，旧图不直接复用。支持范围和实测数据分开记录。

## 功能依赖与 LoRA

[建设原则](project.md#功能扩展与启动成本) · [启动选择](../../ember/execution/startup.py) · [权重准备与切换](../../ember/weights/lora.py) · [CPU 数值测试](../../tests/test_lora.py)

### 离线准备

在本地 PEFT 目录提供 `adapter_config.json` 和 `adapter_model.safetensors`。新建输出目录存放适配器的 `plan.json` 和 `factors.safetensors`，基础 checkpoint 与 Foundry 归档原样保留。准备命令可在隐藏 GPU 的 CPU 环境运行。

```bash
CUDA_VISIBLE_DEVICES="" python -m ember.weights.lora \
  --model "$MODEL" --adapter "$PEFT_DIR" --output "$NEW_LORA_DIR"
```

准备阶段核对目标投影、权重形状、A/B 因子配对、秩与缩放方式，记录原分片、基础配置摘要、文件名、大小、修改时间及因子文件 SHA-256。部署时使用同一份基础 checkpoint，分片元数据变化后重新准备。该计划沿用[投影分片规则](../../ember/weights/projection.py)，与模型的 TP 宽度和图归档分开。稀疏模型在需要时单独加载[专家切片](../../ember/weights/expert_slices.py)。

### 绑定与切换

在原分布式启动命令上追加 `--lora "$NEW_LORA_DIR"`。Python 可向 `DistributedEngine`、`DataParallelEngine` 的构造函数或 `ResidentRuntime.load` 传入 `lora=directory`。每个副本同时使用一套权重，DP 初始化时核对副本间的适配器摘要。

```python
# engine 为已就绪且空闲的 DistributedEngine
reports = engine.set_lora(other_directory)
engine.set_lora()  # 精确恢复受影响的基础投影
```

Worker 可以提前在 CPU 校验并映射因子，待基础权重和图准备完成后按本地切片分块执行 `W ← W + scale × B @ A`，用 FP32 计算并写回原地址。列并行切 B 的行，行并行切 A 的列。QKV、gate/up 只修改相应区间。常驻重载先获得新一代基础页，再绑定本次的适配器。空闲切换沿用有序控制命令，清空前缀 KV，从原始文件恢复旧投影，再合入新投影。逐 rank 确认后完成切换。执行中的请求会使切换被拒绝，Worker 端失败会终止该副本，避免使用部分更新的权重继续服务。

### 检查点

- `execution_stats()['lora']` 为当前计划摘要，基础模型为 `None`。`rank_startup[].stages.lora` 和切换回执给出摘要、投影数、写入字节、CPU 准备耗时、等待及绑定总耗时。准备与等待可能重叠，不能相加当作端到端节省。
- 诊断时显式设置 `EMBER_IMPORT_AUDIT=1`。查看 `startup_stages.imports` 和 `rank_startup[].stages.imports`。控制端记录派发和就绪，普通 Worker 记录入口、建模、图准备前和就绪，常驻重载记录重新装载和就绪。快照只查询已加载模块，正式性能对照关闭。见[导入边界测试](../../tests/test_feature_imports.py)。

首版覆盖浮点 Qwen3、Llama 和 Qwen3 MoE 的标准注意力及稠密 MLP 投影，支持固定秩无偏置 LoRA 与 rsLoRA。按副本合入时，切换和卸载需要保留基础分片可读。副本级合入暂不支持独立专家权重、DoRA、量化权重或旧单卡引擎。已完成小型 Qwen3 的 CPU 数值与分片验证及[原生镜像预装和切换的 GPU 对照](../experiments/2026-12-16-quantization-vision.md)，常驻跨代重载待验收。

### 按请求选择 LoRA

[批内投影](../../ember/weights/batched_lora.py)沿用上面的离线准备格式。部署时可重复传 `--lora-adapter a=/path/to/prepared-a --lora-adapter b=/path/to/prepared-b`，或使用[Python 接口](#请求优先级与过载控制)。请求携带 `adapter="a"`，省略时使用基础模型。只接受部署时登记的名称，未知名称返回 400。

各 rank 在发布显存预算前绑定本地分片，启动记录 `stages.adapters` 包含摘要和因子字节数。批内按实际 token 行应用低秩增量，行并行投影在归约前更新。前缀与同一步预填充生产者按适配器隔离。基础权重和已保存图的地址不变，纯基础模型批仍可重放原图。

[多 LoRA 解码图](../experiments/2026-12-17-lora-graph.md)可选。SAVE 在已有 BF16 FlashInfer 算子资源配置上加 `--lora-graph --lora-adapter a=/path/to/prepared-a --lora-adapter b=/path/to/prepared-b`。Python 可将 [prepare_layout(model, adapters)](../../ember/weights/graph_lora.py) 的返回值传给 `ParallelConfig(lora_graph=...)`。归档记录槽位数、最大秩和投影并集。LOAD 自动读取布局，只需传部署用的 `--lora-adapter`，允许改名、换序或减少适配器。超出容量或投影范围时需重新 SAVE。

贪心解码按行选槽，0 为基础模型或填充。每个 rank 的 `stages.lora_graph` 提供布局、因子和临时空间大小及地址，`rank_final` 中的 `lora_replays`、`lora_rows` 分别统计含适配器的解码步和有效适配器行。

[全层 LoRA 与在线换槽](../experiments/2026-12-17-lora-scale.md)沿用上述 `--lora-graph` 部署。预留槽位数由 SAVE 时提供的适配器数量决定，LOAD 可只绑定部分槽位，也可从空槽启动。Python 的 `DistributedEngine` 和 `DataParallelEngine` 可在运行中管理已准备的目录。

```python
entry = engine.load_adapter("finance", prepared_directory)
answer = engine.generate("hello", 32, adapter="finance")
engine.unload_adapter("finance")
```

加载使用空槽，不覆盖已注册的别名。所有 rank 完成校验和写入后才能接收该名称的请求。多副本逐一准备，任一副本拒绝时撤回已准备的槽位。还有请求排队或执行时拒绝卸载该名称。卸载回收该别名的前缀页引用并清空对应因子，其他名称保留。重新绑定同名时先卸载再加载。可通过 `execution_stats()["lora_slots"]` 核对单副本当前映射。

新 SAVE 在最大秩至少为 8 或目标投影超过 8 个时使用 v5 布局。保留全部纯文本解码桶，另给不超过 16 行的桶捕获共享输入、KV 和工作区的适配器图。单行和连续多行分别走 GEMV、GEMM。多行中含独立适配器行或桶超过 16 行时，采用图外分组前向。小规模 v3 归档仍按原路径重放。换槽使用有序 RPC，会占用服务时间。

按请求 LoRA 支持浮点和 Ember INT8 文本底座的共享注意力与常规投影，与副本级合入、图文、投机、私有注意力 EP 和独立专家权重互斥。普通归档的适配器混批、带适配器的分块预填充和自定义采样使用图外前向。GPU 验证覆盖 Qwen3-32B BF16 TP4 的首层 rank-2 和 64 层 rank-16 受控因子。

## 分布式执行入口

[执行资源绑定](../experiments/2026-12-14-resource-bind.md)。SAVE 沿用 rank 归档 v2 的 `execution_resources.plan`。LOAD 默认消费 dedicated 根槽和直接别名绑定表，按当前张量与句柄核对偏移、地址、资源摘要和生命周期。每个 worker 只在一次 LOAD 内传递已校验快照。设 `EMBER_LOAD_BINDINGS=0` 对照在线编译，查看 `rank_startup[].graph_materialize.execution_binding_source` 的 `archive` / `compiled`。首次 Runtime 校验见 `stages.runtime.archive_runtime_check`。

| 原入口 | 当前入口 |
| --- | --- |
| `python -m ember.cli` | `python -m ember` |
| `ember.distributed.engine.DistributedEngine` | `ember.engine.coordinator.DistributedEngine` |
| `ember.distributed.dp_engine.DataParallelEngine` | `ember.engine.dp_engine.DataParallelEngine` |
| `ember.distributed.{resident,replica_pool,routing,releases,disaggregated}` | `ember.engine` 下的同名模块 |
| `ember.vision` | `ember.multimodal.encoder`、`ember.multimodal.session` |
| `ember.stream_output` | `ember.serving.stream`、`ember.serving.metrics` |
| `ember.serving` 中的处理函数 | `ember.serving.openai`、`ember.serving.http` |
| `ember.scheduling.{constraints,speculation,rejection}` | `ember.sampling` 下的同名模块 |
| `ember.scheduling.mtp_sampling` | `ember.sampling.mtp` |
| `ember.execution.device_sampling`、`ember.execution.draft_lookup` | `ember.sampling.device`、`ember.sampling.draft_lookup` |
| `ember.engine.Engine` | `ember.legacy.engine.Engine` |
| `ember.execution.execution_plan` | `ember.execution.decode`、`ember.execution.prefill` |
| `ember.scheduling.sampling` | `ember.sampling.sampler` |
| `ember.tp_engine.TensorParallelEngine` | `ember.engine.coordinator.DistributedEngine` |
| `ember.tp_contract.TPConfig` | `ember.distributed.config.ParallelConfig` |
| `ember.tp_collective.TPCollective` | `ember.distributed.collective.Collective` |
| `python -m ember.tp_worker` | `python -m ember.distributed.worker` |
| `ember.dp_engine.DataParallelEngine` | `ember.engine.dp_engine.DataParallelEngine` |

旧转发模块已移除。安装后使用 `ember` 或 `python -m ember`，Python 代码请更新导入。其他内部模块按[源码导航](project.md#源码导航)导入。工作组仍使用 `EMBER_TP_PARENT` 监督父进程，归档仍使用 `ember-tp-v2`。CLI 参数、配置字段及 TP 专属模型符号保持原名。

[数值与资源检查](../../ember/diagnostics/)随包提供。开发环境的一次性探针通过 `EMBER_WORKER_PROBES=experiments.worker_probes` 显式加载本地可信模块，默认服务无需实验目录。

## Decode 图桶

[生命周期与执行成本](../experiments/2026-12-14-lifetime-service.md)使用 `--lifetime-admission`，或在 LOAD 使用隐含前者的 `--guard-decode-cost`。直接构造 ParallelConfig 时，后者需要同时启用 `lifetime_admission=True`、`guard_decode_cost=True`。两者均从归档身份排除。要求有物理预算、pack 调度、全 Decode 预算、混合前向与单轮 token 回传，不支持 owner relay。保护模式按实际归档查表，开启 `EMBER_DECODE_LIVE_KV=1` 且绑定 FA2 计划时还检查各 rank 分段槽位，否则仅检查换图。查看 `lifetime_admissions`、`decode_cost_boundaries`、`decode_cost_deferrals`。最后一项是因成本边界推迟的判断次数，可能重复同一请求。

[平均 TTFT 约束](../experiments/2026-12-14-ttft-drain.md)在 `experiments.decode_bucket_density` 的 save 阶段加 `--joint --mean-ttft-ms auto` 或指定正数毫秒。auto 取初选图桶配合自动 KV 容量的预测平均值。候选按含排空的整批吞吐排名，超限方案不可选，无可行解时报错。`joint.json` 保存上限、可行数量、各候选的 `mean_ttft_ms` 和 `drain_ms`。LOAD 仅传 `--joint`。

[容量与图桶联合规划](../experiments/2026-12-14-joint-decode.md)使用 `experiments.decode_bucket_density --joint`。save 读取单一请求形状，写 `save/timing.json`、`memory-plan.json`、`joint.json`。布局改变时再生成 `archive-joint` 并复核物理容量。baseline 按初选归档自动绑定，candidate 使用 `winner.kv_groups` 与对应归档。LOAD 沿用实测容量校验，服务不运行搜索。

[SAVE 后复算](../experiments/2026-12-14-non-kv-prediction.md)使用实验驱动 `--schema`。在首次 LOAD 前写 `memory-plan.json`，记录逐卡非 KV、组数、复算分布和 `layout_matches`。两组共用原 SAVE 归档，baseline 固定初选组数，candidate 由 LOAD 实测绑定。复算结果用于校验，不覆盖归档。

[首次部署预测](../experiments/2026-12-14-decode-forecast.md)使用实验驱动 `--forecast`。独立探测配置提供每卡内部 `budget_mib` 及 `workload`，包含请求数、并发、循环输入输出长度对与运行时预留。选桶结果的 `decode_buckets` 用于 SAVE 和 LOAD，`profile.kv_groups` 仅在 LOAD 通过 `load_kv_groups` 绑定。服务不运行模拟器。

[直接探测](../experiments/2026-12-14-gemm-probe.md)使用 `experiments.decode_bucket_density --direct`。实验驱动在 `save` 内先运行独立 GPU 子进程，读取七桶历史负载和模型配置，写 `probe/samples.json`、`probe/selection.json`。最终 SAVE 使用选定的 `decode_buckets`。服务沿用现有归档及 `EMBER_DECODE_LIVE_KV=1`，无需再次探测。仅实验入口启用。

[按 GEMM 选桶](../experiments/2026-12-14-decode-gemm.md)由实验入口 `experiments.decode_bucket_density --gemm` 在最终 SAVE 前离线执行。先用同配置历史 LOAD 和稠密归档生成 `probes.json`，用有效行 KV 规划校准，按 `selection.json` 的 `decode_buckets` 生成新归档。LOAD 复用原布局入口且开启 `EMBER_DECODE_LIVE_KV=1`。边界与计时只用于离线决策。

LOAD 设置 `EMBER_DECODE_LIVE_KV=1` 启用[有效行分段](../../ember/execution/live_kv.py)，默认关闭。同一布局兼容既有归档。依据各 rank 已验收的 FA2 Tensor Core 配置、每行一个 query tile、固定容量和 merge 布局绑定。仅纯 Decode 末尾补齐时，按本地任务前缀的实际页数更新计划，填充行零分段。满桶、SIMT、无 split 工作区及混合前向沿用原路径。EP 显式占位任务仍属于任务表，DP 副本独立选择。每 rank 的 `stages.live_kv_buckets` 和 `rank_final.live_kv_plans` 记录可用桶与实际命中次数。[TP4 配对验收](../experiments/2026-12-14-decode-live-kv.md)覆盖 B40 服务，其他配置待验证。

[离线选桶实验](../experiments/2026-12-13-decode-auto.md)可从历史 LOAD 统计、目标预算和单张图成本估计生成 `decode_buckets`，复用原 SAVE/LOAD 合同。服务进程无需读取历史轨迹。

worker 引擎用 [DecodeBuckets](../../ember/execution/decode_buckets.py) 统一规划每个 rank 的行数。配置 `ParallelConfig.decode_buckets` 或 `--decode-buckets 1 2 4 8 16 32 36 64` 可增加中间图。列表严格递增，须包含原有全部二次幂并以原最大桶结束，保留混合采样使用的候选归约形状。EP 本地 KV 按各 rank 最大占用槽位选取相同的局部桶。DP 各副本独立选图。准备与执行查同一张表，prefill 图编号从实际 decode 图数量开始。各 rank 的 `stages.decode_buckets` 记录已准备形状，`graph_replay_buckets` 记录重放次数。

设置 `--decode-buckets step4` 或 `ParallelConfig(decode_buckets="step4", ...)` 可按局部容量生成 1、2、4 及后续每四行一档的图，保留原最大桶。局部上限 64 时共 18 张，实际批量最多填充 3 行。归档记录展开后的列表，等价的显式列表和预设可互相加载。

每个 rank 的局部行数上限为 64 时，新建执行计划和 SAVE 默认使用[十桶](../experiments/2026-12-14-default-buckets.md) `1 2 4 8 16 24 32 40 48 64`。其他上限默认仍按二次幂向上取整。离线选桶从必需的二次幂布局开始搜索。

局部上限 64 时，LOAD 省略图桶参数会读取归档布局。旧归档缺少 `decode_buckets` 字段表示七桶，新十桶归档显式记录完整列表。显式参数仍须与归档一致。旧模型要使用新布局，需重新 SAVE 到新归档路径。显式指定 `--decode-buckets 1 2 4 8 16 32 64` 可继续生成七桶归档。

## 并行执行计划

- [ParallelTopology](../../ember/distributed/topology.py) 以副本为单位划分 GPU 和 CPU。显式 EP 与 TP 共用同一组 rank，TP 宽度只能为 1 或与 EP 相同。总卡数为副本数乘工作组宽度。MoE 未指定 EP 时沿用工作组宽度。DP 统计分别报告 `dp_size`、`group_size`、`tp_size`、`ep_size` 和 `attention_dp_size`。磁盘 `ember-dp-v1.tp_size` 沿用旧语义，表示工作组宽度。
- [GroupLayout 和 RequestSlots](../../ember/distributed/layout.py) 规定注意力和 FFN 分片、KV 可见范围、decode 行数。每个副本独立维护请求归属、空行与 relay 槽位。已有本地 KV 的请求不能换 rank，普通混合前向只读共享前缀。
- [GroupPlan](../../ember/execution/planning.py) 在 SAVE 解析通信方式、容量和 EP 图内开关。每组 `complete.json` 的 `execution_plan` 保存版本 3 的载荷和绑定归档身份的 SHA-256。各 rank 的 [AttentionPolicy](../../ember/resources/workspace_plan.py) 必须一致。LOAD 校验身份、版本、摘要及当前后端资格后绑定。无计划且无 rank profile 的历史归档从原配置解析。新归档遗漏计划、显式开关冲突或后端不匹配时报错。
- 新归档可在 LOAD 省略 `EMBER_EP_VOCAB_SHARD`、`EMBER_EP_EXECUTION_FUSION`、`EMBER_EP_SMALL_EXPERTS`、`EMBER_EP_INPUT_STAGING`。旧归档仍需配套启动环境。`EMBER_EP_PLAN_REUSE`、接纳窗口和预算等运行期设置不随这四项恢复。
- [SchedulePlan](../../ember/execution/policy.py) 在配置构造时计算，协调器和 worker 按同一规则解析。新增调度能力在 `SCHEDULING_FEATURES` 登记适用条件，自动选择与显式请求分别处理。统计中 `plan_source` 区分 `resolved`、`archive` 和 `legacy`，`scheduling_policy` 显示当前策略。

### 跨配置能力与审计

- [ExecutionCapabilities](../../ember/execution/capabilities.py) 在配置构造时解析。派生能力和调度规则不进入归档身份。Attention 按每卡 Q/KV 头数、页和 chunk、桶、数据类型、硬件及后端决定 Tensor Core、串行共享和紧凑工作区。归档仍以完整拓扑和捕获配置区分。共享 BLAS 必须通过串行单槽的实际资源检查。
- 固定 KV 和按预算分配 KV 的稠密组在具备提前准备、正数批次预算且不使用专用混合骨干时都可启用请求更替。仅预算路径选物理 KV 回收候选。独立准备的 prefill 图可用 `--coalesce-requests 1` 保存一块加 decode 行。EP 本地 KV 仍走所属 rank 的约束。
- `ParallelConfig.streaming_prefill_tokens`（CLI `--streaming-prefill-tokens`）和 `streaming_ttft_ms`（CLI `--streaming-ttft-ms`）均省略时，准备重叠和混合前向都开启、未配置专用混合主干、未启用 EP 注意力 DP 且整批预算超过 512 行时，默认启用动态限额。按每个副本的执行能力选择。先保护 decode，仅在已有 decode 和 prefill、至少四分之一槽位空闲且无待接纳请求时将本轮 prefill 限为 512 行。其余情况保留原预算。见 [动态 prefill 默认启用](../experiments/2026-12-13-default-prefill.md)。
- 默认首 token 总预算为 2000 ms。调度器按 FIFO 累加扣除前缀命中的剩余行数，除以限额向上取整估算步数，每步耗时采用 `streaming_step_ms`（CLI `--streaming-step-ms`，默认 100 ms）。若任一未出首 token 的请求预计来不及，当步恢复整批预算，保留 decode 行。
- 显式传入 `streaming_prefill_tokens=0` 关闭限额，单独传入正限额保留原有固定策略。只设置 `streaming_ttft_ms=0` 可固定自动选择的限额。自定义动态策略时传入正限额和正 TTFT 预算。仅运行时生效，复用 SAVE。在 `scheduling_policy` 查看生效值，pack 下 `graph_schedule.streaming_steps` 和 `deadline_steps` 分别记录限额和放宽次数，未触发时字段可缺省。
- `recover_backlog=True`（CLI `--recover-backlog`）为可选的积压恢复策略，默认关闭，要求动态限额与正 TTFT 预算。活跃槽位超过 75% 且新提交请求已耗尽 TTFT 时触发，忙期结束后复位。恢复时利用 FIFO 首 token 余量，在 prefill 后最多穿插 `ceil(streaming_step_ms / 30) − 1` 个纯解码步，按 30 ms TPOT 目标估计。`scheduling_policy.recover_backlog` 和 pack 下的 `graph_schedule.drain_steps` 分别报告开关与穿插次数。复用原归档，见[高负载对照](../experiments/2026-12-13-backlog.md)。
- `submit_many`、`submit_token_ids` 和 `generate_stream` 可传同机 `time.perf_counter_ns()` 时间域的 `arrival_ns`。显式传入时一组输入共用同一个到达时刻。未指定时在推理端记录。P0-3 的本机测试入口通过 `X-Ember-Arrival-Ns` 传入计划到达时刻，包含上游和启动等待。跨主机使用前应把已等待时长换算至本机时钟。见 [动态限额实验](../experiments/2026-12-13-deadline-prefill.md)。
- 现用后端对 1、2、4 个组内 rank 分别选择 local、two_shot、multimem。四卡须在 rendezvous 确认 multicast 地址。小消息按 64 KiB 上限及实际算子选择 one-shot、专家 one-shot 或 push。常规 AllGather 在绑定时检查独立或合并的 gather 缓冲区，通信方案与归档不兼容时拒绝恢复。
- `GET /stats` 的 `rank_startup[].stages.optimizations` 报告 Attention、工作区、准备阶段、权重、通信和调度。DP 查看 `replicas[].rank_startup[].stages.optimizations` 与外层 `weight_gather_reason`。新 SAVE 写入各组 `complete.json` 的 `ranks[].stages.optimizations`。审计记录仅供诊断，执行仍读取原有计划和索引。
- 稠密 FlashInfer AOT 及重叠传输允许提前准备图外算子。已验证有分配余量的局部布局在构图时准备，其他布局等 Foundry 关闭分配区域后再准备。使用串行共享槽时保留 BLAS 前缀。完整本地权重在存储就绪即传输时默认短暂推迟后端导入。`EMBER_TP_EARLY_BACKEND` 控制导入，`EMBER_TP_PRIME=0` 独立关闭预热。见[跨配置验收](../experiments/2026-12-13-parallel-capabilities.md)。

## 启动计划

[StartupArtifacts 和 StartupPlan](../../ember/execution/startup.py) 分开处理归档能力和进程级选项。版本 3 的 `GroupPlan` 保存 prefill 初始化方式、CuTe / FlashInfer 离线对象选择和每个 rank 权重索引的摘要。LOAD 从归档恢复这些选择，再绑定本进程的 CUDA、模型存储和传输库。保留版本 2 及更早无计划归档的原启动流程。

- SAVE 和 LOAD 均保留 `EMBER_NONFUSED_INIT_PLAN=1`、`--overlap-weight-loading` 和原并行配置。新 SAVE 选择 `EMBER_WEIGHT_INDEX=1`，按原 checkpoint 分片生成 [weight-index.json](../../ember/weights/weight_index.py)。LOAD 校验模型参数、源清单、索引摘要和传输范围。各副本按需映射原始权重，共享文件页，各自持有两块固定大小的主机中转缓冲区。
- 索引与紧凑权重布局同时启用时，SAVE 为各 rank 写入 [weight-transfer.bin](../../ember/weights/weight_transfer.py)，组计划的可选 `weight_transfers` 保存摘要。记录相对字节偏移、源步幅、配对、补零与合并拷贝边界。LOAD 先校验摘要、源、视图、槽容量和实际地址，再绑定本进程文件与存储。选中计划后校验失败直接报错。旧归档、旧库、映射读取、DP 条带汇集或 `EMBER_WEIGHT_TRANSFER_PLAN=0` 使用原路径。
- 索引直接读文件且 CUDA 初始化仍在推进时，默认提前做一次全代回收，可用 `EMBER_EARLY_WEIGHT_GC=0` 关闭。实际选择见 `stages.weight_gc` 和 `weight_pipeline.transfer_plan`。绑定时间包含线程启动前的预绑定，`total_seconds` 覆盖整段流水线。[同归档对照](../experiments/2026-12-15-weight-transfer-plan.md)。
- LOAD 使用 `EMBER_EARLY_CUDA_INIT=1`、`EMBER_EARLY_MODEL_META=1`、`EMBER_WEIGHT_TRANSFER_OVERLAP=1`、`EMBER_WEIGHT_ON_STORAGE=1` 和 `EMBER_WEIGHT_TRANSFER_LIBRARY`。模型在 meta 设备构建，最终参数存储就绪时启动传输。工作组完成图交接后等待传输线程和最后一次 DMA，再发布 Ready。
- 稠密模型使用 `EMBER_PREFILL_INIT_PLAN=1`、`EMBER_PREFILL_AOT=1` 和 `EMBER_FLASHINFER_AOT=1`。EP 的图外专家前向使用 `EMBER_MOE_AOT=1`。在 SAVE 的实际预热后导出 [SM90 专家对象](../../ember/execution/moe_aot.py)，LOAD 在原预热边界之前绑定。两条路径均沿用原 decode 图协议。
- `rank_startup[].stages` 的 `startup_plan` 报告选择，`weight_pipeline.indexed` 表示实际走索引传输，`native_descriptors` 记录传输描述符数，`moe_objects` 记录专家对象数。见[验收与构建命令](../experiments/2026-12-13-startup-integration.md)。

当前索引路径验证了 BF16 连续目标、TP 行列切片、词表补齐和 EP 32 行交错。启用索引时关闭 `EMBER_PACKED_WEIGHTS`。新 EP 索引传输需要含 `ember_transfer_pairs` 的库。旧库保留原有稠密接口。原 checkpoint 核对配置摘要、分片名、大小和修改时间，不包含全权重内容哈希。

### LOAD 主机准备与通信初始化

[Native LOAD N0–N3](../experiments/2026-12-15-native-bootstrap.md) 使用同一份固定地址权重执行镜像。LOAD 进程启动前设 `EMBER_NATIVE_LOAD=1` 和 `EMBER_WEIGHT_TRANSFER_LIBRARY`。h20 已验证库位于 `experiments/runs/native-bootstrap-20261215/libember_transfer-v2.so`，在[原构建命令](../experiments/2026-12-13-dp-nvlink.md)上增加 `-pthread -DEMBER_NATIVE_LOAD`。保持 `EMBER_EARLY_CUDA_INIT=1`、`EMBER_EXECUTION_IMAGE=1`、`EMBER_WEIGHT_RESTORE=root`、索引直读、传输重叠与原生计划。SAVE 需有 `EMBER_RESIDENT_WEIGHTS=1` 的 VMM 布局。默认关闭。无合格归档或库时显式开启会报错。

- [Bootstrap](../../ember/distributed/bootstrap.py) 在同一 Worker 内保留主上下文。冷启动在 torch 导入前提交任务，映射随上下文启动，后端导入完成后允许密集读取。常驻首次和重载直接放行。预恢复请求仍不读取权重。新任务使用已校验描述符与每 rank 的 `EMBER_WEIGHT_CPU_THREADS`。原生地址由 WeightVMM 接管，停放只撤销物理映射，退出先等传输和图租约结束再释放地址。
- [传输回执](../../ember/weights/native_load.py) 的 `native_bootstrap`、`before_torch`、`mapped_monotonic`、`admit_monotonic`、`first_h2d_monotonic`、`adopt_monotonic` 和 `data_ready_monotonic` 区分提交、映射、放行、拷贝、接管和数据就绪。原生 `total_seconds` 从开始映射算起，含等待放行。开 `EMBER_MODEL_STAGE_PROFILE=1` 可查看 `graph_materialize.bind_gc_seconds` 与 `bind_full_gc`。

[无权重预恢复](../experiments/2026-12-15-prepared-image.md)使用 `ResidentRuntime.prepare_image(config)` 将带 VMM 权重的执行镜像直接恢复到未激活状态。相同配置的 `load()` 首次激活才读取分片并发布 Ready。SAVE 设 `EMBER_RESIDENT_SCRATCH=1` 后，激活区和浮点工作区可在停放时撤销物理映射。独立缓冲区通信使用 `EMBER_IMAGE_STARTUP=operators`，打包通信可用 `full`。

[Resident Runtime](../experiments/2026-12-15-resident-runtime.md) 由服务进程持有，在模型选择前调用 `prepare()`。`load(config)` 返回新的 `DistributedEngine`。SAVE 在执行镜像上启用 `EMBER_RESIDENT_WEIGHTS=1` 后，`unload()` 可排空服务、释放 KV 和权重物理页，保留虚拟地址与图。再次 LOAD 仅在配置、模型身份和归档计划匹配时复用。`close()` 释放所有组。

[通信与图外内核](../experiments/2026-12-15-image-startup.md)在上述镜像上增加 `EMBER_IMAGE_STARTUP`，缺省为 `off`。SAVE 设为 `full` 编译两组对称内存的布局和分配边界，并为每个 rank 生成 QKV、仅 KV、局部候选和全局选词的四个 cubin。LOAD 设为 `full` 启用两项，`comm` 或 `operators` 只启用一项，`off` 用于同归档对照。记录见 `stages.image_startup`、`collective_prepare`、`prefill_collective_prepare`、`image_kernels` 和 `image_kernel_bind`。

通信路径要求打包的 BF16 行缓冲区与 FP32 候选区，按 SAVE 的布局和游标恢复分配效果，使用本进程新建的组、映射和信号区。静态内核要求匹配的 PyTorch CUDA 启动接口、设备能力、源码、张量步长与二进制摘要。显式启用时缺少合格计划或核对失败将停止启动。

[执行镜像 v1](../experiments/2026-12-15-execution-image.md)覆盖已取得 tensor-core 注意力资格的稠密 Qwen3 BF16 TP 路径。按上述索引、AOT 和通信配置启用权重打包、算子资源、QKV 融合和独立 prefill 流。SAVE 另设 `EMBER_EXECUTION_IMAGE=1`，生成每 rank 的 `execution-image.json`，组计划的 `images` 按 rank 保存其 SHA-256。缺省 SAVE 继续生成原归档。

- 镜像归档 LOAD 自动直绑，可显式设 `EMBER_EXECUTION_IMAGE=1` 要求镜像，设为 `0` 可在同归档构造模型做消融。直绑默认使用 `root` 传输和已保存的 prefill 布局，主机准备独立于 `EMBER_EARLY_MODEL_META`。保留原生库、重叠与索引要求。记录见 `stages.execution_image`、`image_read`、`image_bound_monotonic` 和 `startup_plan.early_meta`。
- 旧归档沿用原入口。显式要求镜像但缺失、rank 摘要或传输身份不符、图形状和后端不合格时停止恢复。额外 mixed backbone、EP 和副本权重汇集尚未接入。

[P0-4 prefill 布局复用](../experiments/2026-12-15-graph-handover.md)由 `EMBER_SAVED_PREFILL_PLANS=1` 显式开启。合格 LOAD 从 `execution_resources.contracts.prefill_graphs.plan_layouts` 读取普通双槽预热布局。每槽绑定一次现场计划，核对后端与归档参数，错位拒绝启动。保留 SAVE 长短布局验证、通信映射和原图交接顺序。`stages.prefill_plan_source` 和 `prefill_plan_calls` 记录实际来源和调用数。额外 mixed backbone 沿用原流程，普通 mixed forward 可使用。

[Native LOAD 消融入口](../experiments/2026-12-15-native-load.md)使用 `EMBER_WEIGHT_RESTORE=model|host|layout|root`。`model` 默认按原回调传输。`host` 提前校验 RankArchive 并预绑定文件，`layout` 再从 `weight_layout` 恢复紧凑根和视图，`root` 进一步在根就绪后发起传输。后两者的传输器只借用最终存储。沿用现有归档、地址、别名、租约及全组 Ready 检查。各 rank 的 `stages.weight_restore` 记录实际选择和原因。要求原生索引直读、合并计划、紧凑 BF16 和传输重叠。旧库、无计划或副本汇集保留原路径。选中后验证失败停止 LOAD。新库可选 `ember_planned_clock` 报告读取派发、首笔 H2D 提交及最后流同步的单调时间。

[统一策略](../../ember/execution/startup.py) 将 LOAD 主机准备跟 DP 汇集分开。保留 `EMBER_EARLY_MODEL_META=1` 和已验证的 AOT 归档时，worker 在 CUDA 初始化期间导入符号形状、CuTe、TVM FFI 和 Jinja2。控制器根据 tokenizer_config 和已验证的 Transformers 5.19.0 直接解析 Qwen2Tokenizer，其他配置走 AutoTokenizer。启动统计中的 `preload_host`、`read_files`、`overlap_comm` 是运行期计划，实际读法见 `weight_pipeline.file_reads` 和 DP 的 `dp_transfer_overlap`。

- 符合条件的稠密副本、TP 和 EP 使用有索引的归档和导出 `ember_transfer_files` 的原生库。按原偏移、宽度和步长读取，专家 up/gate 分别读取后交错，保留词表补零。无索引或旧库仍可走原映射流程。同构副本汇集由下节的索引和拓扑规则决定。
- EP4 的 FlashInfer 0.7.4 使用已安装的 SM90 BF16 专家入口和原归一化实现，保留专家对象校验和现场 prefill 预热。TP4 在模型绑定后后台导入通信与注意力模块，主线程仍按原顺序执行对称内存分配、rendezvous、同步、ReduceNorm 工作区创建和图恢复。
- `EMBER_STARTUP_OVERLAP=0` 关闭统一准备。TP4 可单设 `EMBER_COMM_OVERLAP=0` 关闭后台导入。TP1 副本未设统一开关时继续读取 `EMBER_DP_STARTUP_OVERLAP`。SAVE 不受影响。见[分组实测](../experiments/2026-12-13-shared-ready.md)。

### TP2 统一启动与兼容性

- 已验证的 H20 TP2 形状为 BF16、64 槽、上下文 4096、页长 16、chunk 128、每卡 Q32/KV4、head_dim 128。新 SAVE 通过后端文件哈希和签名校验后选择 dedicated-tc，旧 dedicated 归档保留 SIMT。启用提前导入和重叠传输时，`startup_plan.prime_prefill` 在图构建期间准备图外算子，可通过 `EMBER_TP_PRIME=0` 单独关闭。见[实测](../experiments/2026-12-13-tp2-latency.md)。

- TP2 的非融合快速路径可使用上述索引、原生传输和 prefill 归档。SAVE 和 LOAD 均启用 `--overlap-weight-loading`，沿用 `EMBER_NONFUSED_INIT_PLAN=1`。未启用权重重叠的旧 TP2 归档保持原协议。TP2 可提前加载 exact CuTe 和注意力模块，沿用 two_shot 归约，无需加载 TP4 的 MNNVL 后端。
- 支持 `--prefill-decode-overlap`、`--worker-prepare-overlap` 和持久化 prefill 图。TP2 配置在 worker 提前准备并启用批次 token 预算时复用请求更替策略。实测参数及兼容性见[TP2 验证](../experiments/2026-12-13-tp2-ready.md)。

### TP4 主机模块预加载

满足 `overlap_comm` 且归档有 FlashInfer AOT 时，`startup_plan.early_backend` 默认开启。在 CUDA 初始化线程运行时选择 exact CuTe 主机模块并导入通信和注意力依赖。未指定架构时仅在导入期间设置 SM90a，按 rank 选卡后校验设备能力和归档。设 `EMBER_TP_EARLY_BACKEND=0` 回到建模后后台导入。[分组验证](../experiments/2026-12-13-tp-comm-ready.md)。

### EP4 图外 prefill 归档

- 在 SM90、FlashInfer 0.7.4、CuTe 残差主干、EP4 本地注意力与专家 AOT 上，Qwen3 MoE 的 head_dim 128 且无 rope_scaling 时 SAVE 默认启用。设 `EMBER_EP_PREFILL_AOT=0` 可关闭。要求 `EMBER_MOE_AOT=1`、InitPlan、FlashInfer 分页 prefill，不与 prefill 图或私有 FA3 库共用。
- v3 计划的 `group.startup.ep_prefill_aot` 缺省为 false。新归档按 rank 保存 flashinfer-aot 库清单与文件、prefill-norm.json 和 prefill-rms.o。LOAD 读取标记，在图交接后绑定，保留现场完整预热并核对库映射。设 `EMBER_EP_PREFILL_AOT=0` 可单独关闭。见[实测](../experiments/2026-12-13-ep-prefill-init.md)。
- 本地 EP 空闲入场时，目标至少 8 条且已到达至少 2 条可延长一次，时限仍为原窗口两倍。单请求不延长，活跃 decode 不进入该等待。

### DP4 启动期权重 AllGather

[DataParallelEngine](../../ember/engine/dp_engine.py) 在 LOAD 时默认自动选择 NVLink 汇集。需要同机多个 TP1 稠密副本、同一权重索引摘要、连续无补齐且能按副本数均分的 BF16 视图、支持共享映射的原生传输库，以及 NVML 确认各卡之间均支持 NVLink P2P。新 SAVE 在权重索引回执中写入 stripe_unit，表示各连续视图 BF16 元素数的最大公约数，0 表示不支持条带传输。旧回执在 LOAD 读取一次索引推导。各 worker 仍校验自己的索引、参数与源文件。旧库缺失汇集接口、没有索引、拓扑不适用或探测不可用时沿用独立加载。显式 `EMBER_DP_WEIGHT_GATHER=0` 关闭，`1` 强制选择并由调用方保证硬件和库可用。运行时故障直接报错。

[映射与同步](../../ember/weights/replica_gather.py) 通过私有 Unix 域套接字交换 CUDA VMM 句柄，每卡两个 64 MiB 临时设备槽，对端只读。[原生加载器](../../runtime/weight_transfer/transfer.cpp) 只提交本卡负责的 H2D 份额，轮转读取各卡的槽，直接写入最终参数。第 N 轮发布进度前完成本轮 H2D 及上轮全部读取。各卡都进入本轮后，上一轮的设备槽才可复用。最后一轮读完后统一退出并解除映射。运行期指标中 `bytes` 为实际 H2D 字节，`dp_peer_bytes` 为按布局计算的对端接收字节，另用硬件计数验证。

汇集路径默认开启 `EMBER_DP_STARTUP_OVERLAP`。新库用原 SAVE 索引按偏移读取本卡分片，交替填充两个 pinned 槽，文件描述符随传输关闭。上一版 VMM 库仍可走原映射读取。双 AOT 和提前建模同时生效时，CUDA 初始化期间准备主机依赖。匹配已核对的 Qwen2Tokenizer 配置与 Transformers 5.19.0 时直接解析类名，保留每副本独立实例。其他版本走 AutoTokenizer。启动统计增加 `weight_gather`、`startup_stages` 和 `dp_transfer_overlap`。原归档无需重新 SAVE。详见[DP4 启动验收](../experiments/2026-12-13-dp-ready.md)。

## 单 GPU 现代 worker Runtime

`ember --tp-size 1`默认使用`DistributedEngine`和共享 worker 的SAVE/LOAD、调度及图生命周期；`--legacy-single-engine`明确回到原`Engine`及其旧归档，两种归档不能混用。单rank`Collective`使用本地稳定buffer、无跨卡归约或候选gather，仍由共同`ExecutionResources`持有；非融合BF16/FlashInfer fastpath可使用TP1 InitPlan及权重加载/H2D流水。`EMBER_EARLY_CUDA_INIT`、`EMBER_MODEL_META_PREWARM`及已验证Qwen3-32B/H20签名的`EMBER_EXACT_CUTE_NORM`默认开启，旧v1 norm归档须按原合同关闭或重新SAVE。prefill/decode并发、worker准备、整段及页尾prefill图现允许TP1显式开启，单rank图资源登记跳过不存在的gather buffer。新归档与验收见[累计实验](../experiments/2026-12-10-tp1-full-optimizations.md)，原默认路径见[TP1实验](../experiments/2026-12-10-tp1-modern-runtime-startup.md)。

## 原生 DP 副本

`ember --dp-size N --tp-size T` 在单个 HTTP 服务内运行 N 个 Ember `DistributedEngine`；未设置 EP 时每副本 T 个 rank，设置 `--ep-size E` 后每副本 `max(T,E)` 个 rank。每个副本的 worker 环境只暴露 `CUDA_VISIBLE_DEVICES` 中对应的设备，rank 仍为组内序号。DP 入口按在途请求数选副本、轮转处理平局，保留原请求结果和流式事件格式；`/stats`与`/profile`报告各副本，Ready须所有副本完成。启动前一次规划所有 rank 的 CPU，独立副本得到不重复的核心；tokenizer 首次懒导入与 GPU worker 启动重叠。启动线程保持存活到 worker 关闭，以满足 Linux 父线程死亡信号的生命周期要求。

DP SAVE 在根目录创建 `dp_i` worker 组归档，所有副本成功后提交 `ember-dp-v1` 的 `complete.json`；LOAD 先检验 DP 数量、组宽度、模型/执行配置及每个子归档 SHA256，再沿原归档合同恢复。设备 ID 不进入图归档身份，同型号硬件可以迁移；旧单 worker 归档与 DP 根归档不可互换。`--legacy-single-engine`不支持 DP。实现位于 `dp_engine.py`，GPU 资格与启动时间见[原生 DP 实验](../experiments/2026-12-10-native-dp-startup.md)。

## 原生 EP 专家分片

2026-12-11新增验收：EMBER_EP_VOCAB_SHARD=1使attention-DP复用TP VocabHead，只分片untied LM head、embedding继续复制。decode先收集各rank最终hidden，词表分片计算后复用精确FP32候选归约，取本rank输出行；prefill hidden原已复制，所有rank参与投影但不重复gather hidden。对称gather存储采用匹配输入dtype的view，保留候选ID位模式。model_output合同与参数资源布局区分新图，须用ep-vocab-shard-20261211/archive-vocab-shard-v2；旧归档不能混用。受控单项吞吐+1.00%、稳定间隔−2.01%、每卡少444MiB，见[验收](../experiments/2026-12-11-ep-vocab-admission.md)。当前四并发完整性能配置同时使用既有 --admission-window-ms 5及全部前述累计开关，已达647.162 token/s；窗口属运行时策略、不改归档。新词表开关默认0，单请求等待代价见报告末段。

2026-12-11新增验收：EMBER_EP_INPUT_STAGING=1在attention-DP复用TP pinned输入包，batch1每步32字节H2D，改变固定输入布局，须用ep-input-staging-20261211/archive-input-staging新SAVE。EMBER_EP_PLAN_REUSE=1在该路径复用相同indptr/物理页表的已审计SIMT计划，只上传末页长度；跨页/换页走完整plan，恢复后清空缓存键，DMA围栏覆盖末页上传。计划复用为运行时策略，同一新归档可开关；不适用于Tensor Core/step_resources。两项叠加已验收累计LOAD+6.02%、528token全同、零capture，见[图外开销验收](../experiments/2026-12-11-ep-decode-host-overhead.md)。后续本配置性能测试须同时开启这两项及原EXECUTION_FUSION/SMALL_EXPERTS等累计能力；新开关默认0保留消融入口。

2026-12-11新增验收：合格EP decode的完整softmax/top8/归一化合入共享路由kernel，ep_decode_moe v4；显式 EMBER_EP_SMALL_EXPERTS=1 进一步使用原生四token小行数专家，合同升v5，记录up=[16,32,64]、down=[16,64,64]、FP32固定slot顺序合并。资格沿用world4/hidden2048/intermediate768/128专家/top8的准备判定，使用原交错权重；prefill保留CuTe、通信和图生命周期不变。两项累计LOAD+10.46%、528token全同，见[验收](../experiments/2026-12-11-ep-route-small-experts.md)。最终须同时开EMBER_EP_EXECUTION_FUSION=1并用ep-next-small-20261211/archive-small-experts新归档；后续性能测试使用此完整累计配置。小专家默认0可回到v4路由归档；旧v3路由归档须重新SAVE。

已验收组合：EMBER_EP_EXECUTION_FUSION=1复用共享ResidualBackbone、复制词表及双阶段QKV准备融合；ep_execution合同v4标记BF16残差边界、CuTe精确归约与vector8布局、RoPE FMA次序。需新SAVE，最终归档ep-tp-reuse-fix-layout-20261211/archive-tp-reuse-cute-vector8。Qwen3-30B-A3B/H20/TP1×EP4完整累计LOAD吞吐+8.74%，528token及固定上下文logits与原累计基线全同，见[数值修复与验收](../experiments/2026-12-11-ep-tp-reuse-numeric-fix.md)。默认0保留旧归档入口；后续此配置性能测试须开启。TP原FP32残差、add-norm和准备融合默认模式保持。

2026-12-11：精确top-k进一步内联原8项归一化，使用`tl.sum`与`tl.div_rn`并以单warp执行；保留原全专家softmax和并列顺序。`ep_decode_moe`合同升v3，`routing=top8-exact-torch32-normalized-warp1-v2`，需新SAVE；4136行路由逐元素一致，完整LOAD吞吐再+2.76%，见[验收](../experiments/2026-12-11-ep-moe-followup.md)。专家GEMM与确定性finalize实现不变，旧v2记录如下。

2026-12-11：已验收的64行decode tactic且`norm_topk_prob`为真时，top-k选择/排序/int32 ID由固定128专家/top8 Triton kernel完成，保留原全专家softmax、sum/div及当前PyTorch并列顺序。`ep_decode_moe`合同v2加入`routing=top8-exact-torch32-order-v1`，需新SAVE；LOAD零capture，完整输出一致、吞吐+4.28%，见[路由验收](../experiments/2026-12-11-ep-router.md)。选中项softmax数值变换未通过整模型输出验收，不保留。

2026-12-11：已验收Qwen3-30B-A3B形状的fused EP attention-DP decode默认使用64行CuTe tactic；准备阶段选择，SAVE写入`ep_decode_moe`执行资源合同并捕获，LOAD恢复已有图且不调优。prefill策略不变；需要新SAVE，旧归档资源digest不匹配。完整累计LOAD吞吐+21.88%、输出一致，见[验收](../experiments/2026-12-11-ep-decode-tactic.md)。

`ember.models.adapter` 注册 `qwen3_moe`，配置解析支持官方 Qwen3 MoE 的 sparse-step、top-k、专家数和 router 归一化。`--tp-size 1 --ep-size 4` 为纯 EP4：每 rank 复制注意力、词表和 router，只装载四分之一专家；`--tp-size 4 --ep-size 4` 同时使用注意力 TP4 和专家 EP4。纯 EP 在 `ParallelConfig.attention_tp_size=1` 区分归档身份；其他模型原归档字段保持不变。每层专家局部输出通过既有 `Collective.all_reduce` 合并，执行形状固定并可捕获，checkpoint 的远端专家权重不读取到本 rank。纯 EP 暂用复制词表，不接入 expert-aware activation arena、operator resources 或 rank-packed weights。GPU 资格和边界见[EP 实验](../experiments/2026-12-10-native-ep.md)。

纯 EP4 BF16/FlashInfer SAVE/LOAD 可使用 `--overlap-weight-loading` 和 `EMBER_NONFUSED_INIT_PLAN=1`，InitPlan 后端身份为 `bf16-paged-ep4`，与 TP 归档及旧 EP 归档隔离；`EMBER_WEIGHT_TRANSFER_OVERLAP=1` 可在 LOAD 时并行 H2D 和图恢复。新 SAVE 必需，资格与实测见[EP4 启动优化](../experiments/2026-12-11-ep-initplan-startup.md)。

`--ep-fused-moe` 仅对 Qwen3 MoE BF16、SM90、专家宽度32倍数和 hidden宽度8倍数有效；专家 up/gate 由原 checkpoint 直接填充到 32 行交错的唯一参数存储，forward 调用确定性本地专家 fused 算子后沿用原 all-reduce。开关进入执行归档身份，需要新 SAVE；不生成额外权重文件。纯 EP4 实验见[本地专家 fused MoE](../experiments/2026-12-11-ep-fused-local-experts.md)。

已开启 `--ep-fused-moe` 时，可在 SAVE 或 LOAD worker 启动前设置 `EMBER_EP_EAGER_PREFILL=1`，使 prefill 从交错权重临时恢复原 BF16 专家计算，decode 仍调用 fused 算子。默认保持完整 fused；环境变量只切换图外 prefill 执行，不改变 decode 图或归档身份，现有 fused SAVE 可直接 LOAD。LOAD 启动与长输出吞吐的取舍见[EP 数值、启动与长输出验收](../experiments/2026-12-11-ep-three-gaps.md)。

`--ep-attention-dp` 显式开启纯 EP4 的请求本地 decode：要求 `attention_tp_size=1`、非 eager 且与 TP `decode_fastpath` 互斥。服务常驻请求上限由 `--max-batch N` 指定；每 rank 固定行数 `ep_local_batch=pow2ceil(ceil(N/world_size))`，coordinator 为每个请求固定 rank/行，空行执行独立哑任务。每 rank 的本地图只写自身 KV 并采样；专家层 AllGather 全局请求行，经本地专家与 AllReduce 后返回对应行。原生小专家仅处理全局四行，较大形状用 CuTe fused MoE。prefill 仍复制，模型图内贪心投影直接返回 token ID。容量改变图形状和归档合同，需新 SAVE。四槽资格见[原实验](../experiments/2026-12-11-ep-attention-dp.md)，十六槽资格见[新验收](../experiments/2026-12-12-ep-max-requests16.md)。

十六槽执行时，coordinator 按当前活跃请求最高本地行号选择1/2/4行已有图，保持固定 rank/行及归档合同，无需新 SAVE；C4因此仍走四行原生小专家。HTTP 服务等待连接队列设128；空闲接纳以 `admission_window_ms` 为基础窗口，大突发已进入至少半个目标容量且基础窗口耗尽时最多延至两倍窗口。活跃 decode 不等待接纳；上述运行时调整不改变归档身份。[C4/C16验收](../experiments/2026-12-12-ep-c4-c16-followup.md)。

`--ep-decode-relay` 是 attention DP 的运行时设备 token 接力，复用同容量 SAVE 归档。双缓冲按 `rank*ep_local_batch+row` 定位，下一轮跨环槽使用全局行数作为跨度；worker 完成围栏后合并各 rank 的采样结果。关闭时沿用同步 EP decode。四槽配对结果见[EP relay 实验](../experiments/2026-12-11-ep-relay-throughput.md)，十六槽结果见[新验收](../experiments/2026-12-12-ep-max-requests16.md)。

## 模型适配与数值

`ember.models.adapter` 注册 qwen3/llama/qwen3_moe，负责结构、权重分片迭代和执行组合检查。`models/dense.py` / `dense_tp.py` 共享 decoder、paged KV 与 packed/vocab 执行；Qwen3 和 Qwen3 MoE 保留 Q/K Norm，Llama 省略 Q/K Norm。原 Qwen3 导入入口为兼容包装。

Llama default/llama3 RoPE 在物化时建立固定 FP32 频率，前向不替换地址或按实时长度重建资源；scaled RoPE 不走默认 theta-only FlashInfer 入口。Llama 禁止 Qwen3 专用 decode_fusion，也未取得其免 forward 初始化资格。

`LlamaConfig.residual_in_fp32=True` 为静态 TP fastpath 策略。`ResidualBackbone` 和混合 dtype add-RMSNorm 原位维护 FP32 残差并返回 BF16 激活；权重、GEMM、KV、通信 dtype 不变。GraphManager 不感知该模型差异。真实 GPU 范围与数值门槛见[最终精度验收](../experiments/2026-12-05-bf16-residual.md)，不能外推未融合 Llama、8B 或长上下文。

`StopTokens` 按 tokenizer→模型 config→generation_config 读取 EOS；显式 null 表示无默认终止。请求入场冻结 `eos_token_ids`，所有完成路径遇任一 EOS 结束并释放请求页引用，缓存引用独立持有。

## Rank-local权重产物（显式实验候选）

`EMBER_PACKED_WEIGHTS=1`仅在InitPlan SAVE/LOAD生效：SAVE图capture后再次读取原checkpoint，按TP切分和packed参数映射写出每rank的`rank-weights.bin`与最后发布的`rank-weights.json`；LOAD先核模型参数签名、rank、dtype、原checkpoint配置哈希及分片大小/mtime，再mmap二进制文件，复用原`WeightPipeline`双槽pinned host/H2D和同一图归档。缺失或不匹配直接拒绝，不回退原始分片。产物约15.26GiB/rank，SAVE额外约15s；仅单配置LOAD启动改善0.410s，默认关闭，证据见[实验](../experiments/2026-12-10-rank-weight-packing.md)。

## Coordinator tokenizer/worker 启动重叠（显式候选）

`EMBER_TOKENIZER_OVERLAP=1`令coordinator在`_start_workers`完成控制通道派发后再加载`AutoTokenizer`和`StopTokens`，与rank模型存储、通信和权重准备重叠。`_receive_all`及全组`commit_ready`仍在tokenizer和所有rank就绪之后，未提前接受请求；worker不依赖coordinator tokenizer。默认关闭，不改变归档身份或执行热路径；Qwen3-32B TP4的同归档LOAD启动少4.535s，见[实验](../experiments/2026-12-10-tokenizer-worker-overlap.md)。

## 执行计划与初始化合同

### CUDA 初始化期间构建模型

在 Qwen3-32B BF16 TP4 LOAD 开启提前 CUDA、`pack_tp_buffers` 和 prefill AOT 时，设置 `EMBER_EARLY_MODEL_META=1` 可提前按 rank 与 world size 构建 meta 模型。词表分片和各层持有同一个 Collective，在 Gloo 就绪并完成 Foundry 初始化后核对拓扑并绑定流。GPU 存储、通信和图仍按原顺序准备。默认关闭，复用现有 SAVE。已验收的累计配置见[配对结果](../experiments/2026-12-12-early-meta.md)。

### LOAD 原生权重传输

独立权重传输支持在 `WeightPipeline` 中显式传 `mapped=MappedTransfer(directory, depth=2)`。用 `python -m ember.weights.mapped_transfer ARCHIVE DIRECTORY` 从已校验的 SAVE 传输计划生成窗口，复用原始权重文件。每个窗口最多 512 MiB，`depth=1` 串行，`depth=2` 流水。限无配对、无补零的紧凑权重读取。需独立文件传输及支持只读页注册的新库，不与写合并、独立提交、TP 协同读取或 DP gather 组合。默认关闭。[TP2 数据与计时](../experiments/2026-12-26-weight-mmap.md)

`EMBER_TP_READ_PLAN` 指向同机 TP 协同读取计划，默认未设置。SAVE 从各 rank 的传输计划中找出能拼成完整文件行的分片，LOAD 核对各 rank 的计划摘要，创建本次启动专用的共享锁页槽。每个 rank 读取一部分完整行，直接填入各自目标槽，等整块到齐后各卡独立提交 H2D。`weight_pipeline` 记录 `tp_cooperative`、`tp_shared_blocks`、`tp_shared_bytes`、`tp_preadv_calls`、`tp_read_seconds` 和 `tp_sync_seconds`，后两项已计入 `host_prepare_seconds`。`EMBER_WEIGHT_READ_512K=1` 可单独放大连续读取步长。协同槽与写合并互斥，DP gather 暂不适用。[TP2 结果和用法](../experiments/2026-12-26-weight-coop.md)

传输计划支持两个独立实验开关，默认均为 `0`，继续使用原 SAVE 归档。`EMBER_WEIGHT_WC=1` 分配写合并锁页槽，`EMBER_WEIGHT_ASYNC_SUBMIT=1` 让填槽和 CUDA 提交分线程执行。后者的 `copy_wait_seconds` 包含与填槽重叠的 DMA 事件等待。用新编译的库设置 `EMBER_WEIGHT_TRANSFER_LIBRARY`，在 `weight_pipeline` 中核对 `write_combined`、`async_submit` 和 `transfer_plan`。[TP2 实测及实现](../experiments/2026-12-26-weight-overlap.md)

BF16 TP4 dense fastpath 在 InitPlan、紧凑参数、重叠读权重、`EMBER_WEIGHT_TRANSFER_OVERLAP=1` 和 `EMBER_WEIGHT_ON_STORAGE=1` 下，可将 `EMBER_WEIGHT_TRANSFER_LIBRARY` 设为可信的离线构建库绝对路径。LOAD 将映射的 1D/2D 同类型权重视图批量交给 [C++ 传输循环](../../runtime/weight_transfer/transfer.cpp)，保持原双槽和最终参数地址。传输线程排空独立流后释放槽，主线程在图交接后检查传输错误并提交全组 Ready。默认关闭，无需新 SAVE，见[构建与实测](../experiments/2026-12-12-native-transfer.md)。

### TP4 对称内存布局

非融合 BF16 TP4 decode fastpath 可在 SAVE 和 LOAD 同开 `ParallelConfig.pack_tp_buffers=True`（CLI `--pack-tp-buffers`）。每条流的 BF16 归约区和 FP32 候选区共用一次 rendezvous 和同一底层存储，尾部按 16 字节对齐，两个视图不重叠。并行 prefill 仍独立创建通信组、存储、信号和流。开启时布局进入归档兼容性，需新 SAVE，默认关闭保留原归档。资源规划算法的精简不改变计划描述，见[验证数据](../experiments/2026-12-12-packed-tp.md)。

### 图外 prefill 离线准备与提前传输

Qwen3-32B BF16 TP4/H20、prefill InitPlan、QKV 融合及精确 CuTe 下，SAVE 与 LOAD 同开 `EMBER_PREFILL_AOT=1`，每 rank 随图归档保存两个动态行数、宽 5120 的归一化对象及 `prefill-norm.json`。LOAD 校验原 norm_dispatch、CuTe 和 TVM FFI 版本及对象哈希，绑定首层输入与残差路径。Triton 缓存键在本机与导入并行计算。叠加 `EMBER_FLASHINFER_AOT=1` 将 SAVE 用过的图外 attention、SiLU 库存入 `flashinfer-aot/`，LOAD 校验并在 Ready 前核实映射，与私有 FA3 互斥。两项均需对应的新 SAVE，只使用可信归档，缺失或不符时拒绝启动。

TP4 紧凑权重、InitPlan 和提前 H2D 已开启时，LOAD 可另设 `EMBER_WEIGHT_ON_STORAGE=1`，由 `allocate_dense_tp` 在最终参数视图与别名稳定后调用 `on_storage(model)`，复用 WeightPipeline。后续算子绑定和 RoPE 准备不读取参数内容。保留图交接后的传输完成检查及全组 Ready。三项默认关闭，见[实测与归档](../experiments/2026-12-12-first-use.md)。

### 整批 token 预算

`ParallelConfig.batch_token_budget=0` 保持原chunk轮转。正值要求coalescing及`mixed_forward`，须在`max_batch`与已有`prefill_capacity`之间，且不同时设置独立`mixed_prefill_tokens`。调度先选择并保护decode，再按活动请求顺序分配剩余预算给未完成prefill；单请求可超过原chunk128，但联合前向总行数不超预算。沿用原页/COW、设备token relay与完成围栏，纯decode保持原融合图。字段不进入compatibility，当前2048候选复用原归档，未命中采样图时使用已有eager路径，不允许LOAD捕获。默认关闭；C16平均TTFT/吞吐改善但流式P99回退，见[实验](../experiments/2026-12-08-token-budget-c16.md)。

[DP4 长输入](../experiments/2026-12-13-dp-turnover.md)的 TP1 副本在设定正数整批 token 预算、worker 准备重叠且启用 turnover 时使用 pack 和混合注意力选择。TP1 合批可设 `--coalesce-requests 1`，SAVE 容量为一块加 decode 行，短请求仍可合批。H20 Qwen3-32B 单卡 batch 4、context 4096、页长 16、chunk 2048、已验收后端与输入签名使用 FA2 Tensor Core decode。分块与容量进入归档身份，预算是运行参数。

[EP4 分片 prefill](../experiments/2026-12-13-ep-local-prefill.md) 使用 `--ep-prefill-dp`，需要合批、FlashInfer、fused MoE、attention DP、`EMBER_EP_EXECUTION_FUSION=1` 和 `EMBER_EP_VOCAB_SHARD=1`。新请求等长、完整、可均分且没有在途 decode 或旧 owner 时，按请求轮转切分注意力及 KV，保持同一 decode 槽位。分片 prompt KV 只在所属 rank 有效，不能发布为全局前缀。该开关不改变归档。小批量 MoE 的 `--ep-one-shot` 改变 decode 图并进入配置身份，需匹配 SAVE 和 LOAD。

[EP4 长输入](../experiments/2026-12-13-ep-production.md)在 fused MoE、attention DP、FlashInfer 下，省略 `prefill_chunk_size` 时 LOAD 读取归档容量，其他模式在 `max_context >= 2048` 且开启 turnover 时使用 2048。分块至少 2048 时自动启用 pack，`--disable-turnover` 可关闭。EP `--coalesce-prefill` 按 `coalesce_requests` 扩大 SAVE 容量，`--batch-token-budget` 在容量内合批。实验性 `--mixed-forward` 只合入尚未分配本地 decode 槽且持有主机 token 的行，整步需无待完成 decode。共享前缀只发布所有 rank 都写过的 prefill KV。

`ParallelConfig.optimize_turnover=True` 在 TP4、正整批 token 预算、弹性 KV 显存预算和 worker 准备重叠同时启用时生效，跳过 `mixed_backbone` 和 `ep_attention_dp`。调度按目标分块回收前缀，物理组按叶节点和驻留页数初筛。图外混合批中，单行查询过半且 FlashInfer 自动选择 FA3 时使用 FA2。开关不进入归档兼容键。设置 `optimize_turnover=False` 或 CLI `--disable-turnover` 可做[同归档消融](../experiments/2026-12-12-tp-production.md)。

### 空闲请求接纳与单次分词

`DistributedEngine.submit_token_ids`与文本提交共用Request/EOS/队列路径；`generate_stream(..., prompt_token_ids=...)`接收调用方已经分词的输入。HTTP完成长度校验后传入同一token ID序列，模型输入及usage计数保持一致，避免再次encode。

`ParallelConfig.admission_window_ms`为运行期参数，默认0，不进入归档身份。只有引擎空闲且pending decode已flush时，`_admit_idle`才按固定截止时间收集请求；合批容量达到后提前结束，活动prefill/decode仍非阻塞收队列。关闭/诊断标记终止收集，按原顺序处理。统计在 `execution.admission_coalescing`，窗口时间包含CPU接纳工作。4ms在C16[各一次LOAD](../experiments/2026-12-08-admission-coalescing.md)中实际0.904ms凑齐16请求，HTTP吞吐+3.70%、全段decode尾部改善，平均TTFT增加51.535ms；需显式启用，不外推孤立请求或持续负载。

### Decode通信与归一化融合（C16候选，默认关闭）

`ParallelConfig.decode_reduce_norm` / `--decode-reduce-norm`仅允许TP4、BF16、Qwen3非`decode_fusion`的fastpath，进入compatibility，需新SAVE。`Collective.reduce_norm_scope()`只在decode前向中推迟row GEMM的归约；128处残差norm边界使用FlashInfer MNNVL融合，embedding独立归约，prefill私有collective不变。

`ReduceNorm`将协议flags声明为external tensor，工作区handle保有当前multicast/local/peer-table地址；SAVE记录合同与源码哈希，LOAD重建peer映射并绑定，物化后重置Lamport状态，再发布Ready。图租约释放后才销毁工作区。PDL关闭、输出复用row storage、残差独立维护。固定同批C16吞吐+2.75%，HTTP C16持平、尾延迟并非全面改善，详见[验证记录](../experiments/2026-12-08-decode-reduce-norm.md)。

### 预算内物理 KV 前瞻

物理预算开启时，采样prefill/首个采样单token命令用 `Scheduler.decode_lookahead_groups()` 预览活动请求未来最多64token的需求。`PackedFreePages.lookahead_groups()`按原分配顺序扣除live空洞，最多4组且不超过预算余量，不分配逻辑页。

`KVResidencyTracker.reserved`临时保有这些backing组，与页引用共同决定原commit/release。实际活页优先，超预算先撤销无引用spares；idle/EOS排空及trim清除未使用预留。原worker drain/VMM写前读后边界保持。运行期物理预留不改变固定VA、图合同与SAVE/LOAD身份；原“按引用组”驻留另允许上述受预算限制的短暂预留。验证见[物理KV前瞻](../experiments/2026-12-08-kv-lookahead.md)。

### Mixed prefill 运行期预算（C16 LOAD 已验证，默认关闭）

`coalesce_requests` 将跨请求合批上限纳入 SAVE 规划，默认4维持旧归档身份；增大时进入 compatibility，并扩大既有输入/activation/通信容量。图形状保留原1–4请求档，再增加较大2的幂档；16请求配置新增1024×8和2048×16双槽图，需新SAVE。没有ready decode时调度可用该容量，有decode仍沿用原共享预算。[C16对照](../experiments/2026-12-08-framework-parity-c16.md)已验证4→16的LOAD输出与零capture；16之外的大档位未GPU验收。

`mixed_forward` 为独立运行期候选，要求已有prefill/decode私有存储和首token relay，mixed预算加max_batch不得超过prefill容量。联合命令将decode放在prefill输入前部，host占位token在H2D后由TokenRelay补齐；一次eager模型前向的输出依次对应decode、采样prefill，沿用原ticket/EOS生命周期。仅小型greedy候选表补齐到已有decode桶，模型/GEMM不补齐；不新增capture、不改变归档身份。固定C16已验证，默认关闭，未与16请求大合批组合验收。

`ParallelConfig.mixed_prefill_tokens=0` 保持既有共享预算；正值要求 `prefill_decode_overlap` 且不超过 `prefill_capacity`。有 ready decode 时先按原规则选择/保护 decode，再独立使用该 prefill 预算；无 ready decode 时沿用 coalescing。保持 chunk 上限、轮转、前缀和页引用规则。该字段不进入 compatibility，资源容量及持久化图不变；图形状规则由 CPU-only `prefill_shapes` 供 SAVE、LOAD 和诊断共用。

`profile_report().scheduling` 仅在 profile 开启时记录 coordinator 规划墙钟和形状资格统计；实际 GPU 重放数看 `execution.rank_final`。候选及验收入口见[CPU 实现记录](../experiments/2026-12-08-mixed-prefill-cpu.md)。

预算256的固定长度C16 LOAD输出及零capture已通过；单轮吞吐+1.41%，但最大输出间隔增加，图覆盖不变，继续默认0。结果及边界见[LOAD 对照](../experiments/2026-12-08-mixed-prefill-c16.md)。

### Paged decode 的调度元数据

`TokenTask.context_blocks`为可选页号tuple。TP引擎在FlashInfer且非native decode_fusion时启用`Scheduler.paged_context`：context_slots为空，write_slot与有效context_length保持；执行计划直接拼接页表及last_page_len。其他路径沿用完整context_slots。该选择仅影响本进程组host/RPC表示，不变更图资源、SAVE/LOAD合同或逻辑页申请；协调端与worker须同版。证据见[页表调度](../experiments/2026-12-08-decode-gap.md)。

### Decode 准备融合与输入包

Tensor Core decode合格且模型存在`prefill_prepare_contract`时，paged decode复用该准备kernel，新增`decode_qkv_prepare`合同（phase=paged-decode，operations=qk-rmsnorm/rope/kv-write）。Q/K norm维持BF16边界，KV按实际stride写入，Q由独立图池/eager存储持有；需新SAVE，沿用原资源/恢复路径，无新开关。

StepResources的paged decode只清零、上传四个max_batch长度字段（tokens/positions/slots/lengths），完整context尾部无消费者；inactive padding及原DMA event保持，dense fallback和prefill仍完整填充。固定布局/地址不变，此项可复用已有归档。完整模型及尾延迟证据见[实验](../experiments/2026-12-08-decode-prepare.md)。

### Tensor Core decode attention

合格H20/TP4/Qwen3-32B BF16执行签名（max_batch64/context4096/page16/chunk128、每rank Q16/KV2/head128、pinned输入、原后端hash及Torch版本）自动选择FA2 Tensor Core decode并允许动态split-KV，不增加CLI开关。`decode_attention`版本1合同记录后端、split策略与单token查询；`qo_indptr`加入原ExecutionResources、operator metadata绑定及SAVE/LOAD静态地址核验，需要新SAVE。整数workspace以同一split策略在上下文上界定容，CUDA Graph保持固定padded容量，运行期更新其内部元数据；图生命周期、KV及完成围栏不变。其他签名保持原路径。完整输出、恢复及吞吐资格见[实验](../experiments/2026-12-08-tensor-core-decode.md)。

### 既有执行资源

词表fastpath的`model_output`合同由`greedy_output.output_contract`定义并纳入`ExecutionResources` digest：生成结果为int64 token ID，候选为FP32 `[score,id,0,0]`，rank-major汇集与局部首索引最大值保持最小全局ID的并列规则，padding不参与。合同版本2记录`cuda_reduction=fused-candidate-and-select-v1`：GPU局部归约/候选生成、全局选择分别一个kernel，CPU沿用Torch参考，NaN优先并取最低全局ID。C64/TP4对称候选buffer为4096 B。`DecodeExecutionPlan`与正常`PrefillExecutionPlan`使用该结果，`logits_required=True`保留完整logits；后者通过显式CPU/Gloo诊断汇集，不占用词表大小的常驻对称buffer。`GraphManager`直接消费token ID，图输出租约沿用原合同。该输出行为在当前`dense-decoder-v5-prepared-norm`中保留，使用新SAVE；输出验证见[融合修复](../experiments/2026-12-06-greedy-fused.md)。

CUDA BF16优化模型在分配阶段建立共享`PreparedNorm`：固定现有norm后端、PDL和设备能力，所有norm消费已绑定调用。`norm_dispatch`合同版本1记录后端、PDL、capability、安装norm源码SHA256、2D输入及worker生命周期，进入原ExecutionResources digest；执行中不重新选择后端。对应fastpath身份`dense-decoder-v5-prepared-norm`，需新SAVE，GPU资格见[主机优化实验](../experiments/2026-12-06-prefill-host.md)。

`EMBER_EXACT_CUTE_NORM`默认`1`、显式`0`关闭；默认只对已验证Qwen3-32B BF16/TP1或TP4/H20静态签名选择精确CuTe路径，其他配置仍用原绑定。合格SAVE/LOAD直接导入已安装FlashInfer的原`rmsnorm_cute`与`fused_add_rmsnorm_cute`函数，绕开包级广入口；`norm_dispatch`升级为v2，增加两个原函数源码SHA256和绑定方式，因而需新SAVE。CuTe后端、PDL和运算参数保持原值；GPU图仍走原持久化归档。旧v1归档可显式设`EMBER_EXACT_CUTE_NORM=0`加载，不能用v2路径直接LOAD。固定配置的[精确绑定实验](../experiments/2026-12-10-runtime-exact-cute-norm.md)、[六轮对照](../experiments/2026-12-10-runtime-startup-switch-stability.md)和[默认开启验收](../experiments/2026-12-10-runtime-startup-default-on.md)见记录。

`ParallelConfig.worker_cpu_affinity=True`在启动阶段按调用方cpuset和GPU NUMA规划互异物理核；`commit_ready`携带各rank的`host_cpu`，worker只绑定当前执行线程后完成全组Ready。`rank_startup.host_cpu`记录实际选择；物理核不足时保留继承mask。该选项是当前主机放置，不进入GPU归档兼容身份；`--no-worker-cpu-affinity`保留继承mask，准备及图物化阶段仍沿用原放置。

`DecodeExecutionPlan` 拥有静态输入、attention workspace、填充及 forward；`PrefillExecutionPlan` 在 decode 图地址固定后建立 eager workspace。`GraphManager` 统一 capture/SAVE/LOAD/replay 与输出所有权，通过 execution resource providers 获取通信地址，不派生模型专属生命周期。

`InitContract` / `InitResource` 声明版本、有序依赖及资源恢复策略；`BoundInitPlan` 绑定当前 `prepare/reset` 回调和强 owner。`record_initialization` 保存 version=2、完整合同和真实 driver events；`restore_initialization` 先核合同再恢复分配。opaque 库内部状态不由该合同自动序列化。

合格 Qwen3 TP4 fused SAVE/LOAD 自动使用真实分配重放、KV/通信重置、CPU 权重双缓冲、提前 module/exec 预热及逐图交接。`WeightPipeline(model, shards)` 分离地址准备和数据填充。`bucket_restored_seconds` 仅表示图交接；权重/运行状态/prefill/全 rank 完成前不得执行或发布 Ready。其他后端保留通用 warmup。

非fused BF16 TP4 FlashInfer实验入口 `EMBER_NONFUSED_INIT_PLAN=1` 使用独立 `bf16-paged-tp` InitContract revision 1，沿同一记录/重放与权重流水线跳过LOAD decode warmup；再启用 `EMBER_PREFILL_INIT_PLAN=1` 且 `prefill_graphs` 已启用时修订为 revision 2，SAVE在图capture前记录 eager prefill 初始化事件，LOAD只绑定当前进程FlashInfer planner并跳过两次prefill前向。两版归档合同不互换，均需对应新SAVE；默认路径不变。固定Qwen3-32B TP4/B64/context4096的GPU资格与首次请求代价见[decode流水线](../experiments/2026-12-09-runtime-startup-pipeline.md)及[prefill流水线](../experiments/2026-12-09-prefill-init-pipeline.md)。

`restore_init.configure_runtime()` 固定合格 Runtime 策略，不接受 prepared/retained/source_graph 等旧实验选择。[活动补丁](../../runtime/native_restore/README.md)不包含这些失败或收益不稳定的分支。

## 统一资源合同与 workspace 规划

合格Qwen3非fused形状（context64及4096固定签名）通过`compact_decode_int_qualified`沿用后端文件hash与固定签名。`bind_decode_int_workspace`在首次plan/capture前按最大context查询并绑定独占整数工作区；各bucket计划内容不共享。尺寸通过已有ExecutionResources storage/view合同进入归档digest及图租约，LOAD重新创建同尺寸后匹配；float workspace与自动KV预算保持原合同，逐token不增加查询。GPU资格与数据见[定容记录](../experiments/2026-12-06-compact-attention-workspace.md)。

`resource_schema` 的 `ResourceSpec` 区分逻辑身份、owner、storage、地址策略、恢复策略和复用能力；`ResourceUse` 声明字节范围、访问模式和内容版本；`OperationSpec` 声明依赖与 address/content/backend/group 就绪要求。描述必须在 JSON 往返后保持相等，不持久化 tensor、event 或当前进程 handle。

`compile_plan` 是准备阶段的 CPU 分析：检查 alias 范围、依赖、内容产生/覆盖及无序冲突。只有后端明确授予 capability、完整范围、相同 owner/串行完成域且没有持久内容消费者的 scratch 才可共槽。`scratch` 不承诺覆盖所有字节，也不产生可供后续读取的内容版本；`discard_write` 则需要显式版本。串行域是调用方必须兑现的执行合同，不是由名称推导出的 CUDA 同步。

`BoundResourceSet` 以 rank/group/generation/device/context 绑定当前 owner，按首次使用通过现有 `ResourceCatalog` 物化槽位；校验跨槽实际重叠、强 owner、图地址 pin 和带 epoch 的完成凭据。地址已绑定不等于内容/后端/组就绪；这些状态由真实 provider 发布。当前热路径仍用保留 tensor 与已有 worker 同步，不逐 token 遍历注册表。关闭顺序为 drain、释放 prefill wrapper、销毁图/unpin、释放 slot、释放通信。

`DecodeExecutionPlan.prepare_resources` 在 bucket 分配前规划 float workspace，prefill 在图物化后绑定。`bind_execution_resources(entries)` 借用已分配的权重、模型 buffer、KV、通信、图输入/staging 与 int workspace，构建 `ExecutionResources`：按真实 storage 归并别名，描述 dtype/shape/stride/offset 和 device/host_pinned/host；分配与初始化仍由原模块执行。通信 provider 使用 `register_resources(resources)` 注册 storage 与当前进程 rendezvous owner。

GraphManager 在物化前绑定合同；图建立后同时 pin workspace 与全局/当前 bucket 的执行资源，`graph.reset()` 成功后才 unpin。外部 handle 与 storage 都参与图租约。权重消费、prefill 和全组同步完成后，worker 调用 `publish_ready()` 发布并核对 content/group 要求；地址就绪允许先于权重内容就绪，不改变延迟加载时序。CPU staging 地址不参与跨进程固定地址核对。`InitContract.resource_schema()` 继续导出后端初始化依赖。

`workspace_plan.production_workspace_plan` 根据受控执行形状、SM/Torch 与五份实际 FlashInfer 后端源码哈希选择已验收共享策略；其他配置使用独占槽位。每 rank `ember.json` 保存 workspace plan 和完整 `execution_resources` 合同，兼容身份包含两者 digest；TP 配置为 `resource_schema=execution-resources-v2`。必须新 SAVE，缺失或不匹配时拒绝 LOAD。范围与实测见[workspace 验收](../experiments/2026-12-05-resource-schema.md)和[执行资源扩展](../experiments/2026-12-05-execution-resources.md)。

## 图、通信与 rank 所有权

`GraphMemory`作为执行资源provider声明共享capture pool、`serial-worker`完成域及`until-next-worker-execution`输出内容生命周期。Foundry SAVE各bucket使用同一pool；归档输出后以CUDA array view借用地址，视图保留graph owner并释放原allocator Tensor，使后续capture可复用空间。LOAD沿用原地址/allocator事件恢复，采样在接受下一次执行前完成；所有bucket图的资源租约释放后再关闭owner。合同进入`ExecutionResources` digest，需新SAVE。当前验收见[共享图池](../experiments/2026-12-06-graph-memory.md)。

`ResourceSpec.reuse='transient'` 与 `compile_plan(..., share_transients=True)` 支持执行内内容生命周期规划：单个全覆盖 discard_write 生产者及显式版本消费者，经依赖偏序证明不重叠后 best-fit 共槽；provider capability 与 owner/dtype/初始化策略一致。原 scratch 共槽合同保持不变。

`ParallelConfig.activation_arena` 将 dense TP QKV、gate/up、SiLU 输出接入同一执行路径，在 capture 前建立固定 storage，GEMM/SiLU 使用 out。`ActivationArena` 的完整计划由 `ExecutionResources.contract` 纳入归档 digest，与原执行资源同时 pin/unpin；关闭时恢复模块并释放资源。它叠加在现有 workspace/自动KV/fastpath 上，不建立另一套引擎。`rank_startup.resource_memory` 提供按 owner/内存位置去重的 storage 账目；静态激活槽位差额不计入自动KV可用预算。CPU已验，GPU状态见[建设记录](../experiments/2026-12-05-activation-arena.md)。

该入口最新累积启用 `StepResources`：decode/prefill共享固定int64 host/device包，CPU int32 attention元数据单独物化；所有bucket保留同一字段基址。host改写先等前次H2D event，device读写依靠原worker stream顺序；attention `plan(non_blocking=False)` 保持同步消费边界，后端int workspace仍独占。完整布局进入execution contract，需要新SAVE。`DenseForCausalLM.prefill_chunk(..., positions=None)` 可消费staging提供的位置张量，默认语义不变。

`WeightPipeline` 的两个host槽位由同一schema/binder声明与持有，合同及live bytes写入已有metrics；close先排空DMA并结束producer，再清ready队列、关闭shard迭代器和释放槽位。它属于启动期，CPU地址不持久化、不被模型图pin。当前累计CPU/GPU状态见[step资源记录](../experiments/2026-12-05-step-resources.md)。

LOAD InitPlan 且已有权重流水时，`EMBER_WEIGHT_TRANSFER_OVERLAP=1` 在模型存储稳定后启动单独 CUDA stream 的权重消费线程；producer仍只写两个 pinned host 槽。图恢复只绑定地址，handover 后必须 join 传输线程及其 H2D event，再进入 warmup/Ready；失败关闭取消 producer 并等待 consumer。该运行期时序不进入归档身份，验证见[权重传输流水](../experiments/2026-12-10-runtime-weight-transfer-overlap.md)。

`EMBER_WORKER_CPU_THREADS`设worker常规PyTorch CPU算子线程数；LOAD可另设`EMBER_WEIGHT_CPU_THREADS`仅覆盖模型创建后到权重/图物化完成的阶段，随后恢复常规线程数。两者不进入归档身份；四线程服务、八线程权重的单配置验收见[阶段线程记录](../experiments/2026-12-10-runtime-phase-cpu-threads.md)。

`EMBER_EARLY_CUDA_INIT=1`在worker接收启动配置前通过Driver API的单后台线程保留对应设备primary context，`run`在`torch.cuda.set_device`前等待并传播初始化错误，worker关闭后释放本方引用。它只改变当前进程CUDA初始化时序，不修改模型、图或SAVE合同；验收见[冷启动记录](../experiments/2026-12-10-runtime-early-cuda-context.md)。

`EMBER_MODEL_META_PREWARM`与依赖的`EMBER_EARLY_CUDA_INIT`均默认`1`，分别可显式设`0`关闭；若提前CUDA关闭，meta预热没有可重叠窗口而不运行。worker在等待primary context时创建并丢弃两个小meta模块，提前触发PyTorch首次模块初始化；随后仍从当前配置正常构建模型。无持久化资源或SAVE合同变化，见[启动验收](../experiments/2026-12-10-runtime-meta-prewarm.md)与[默认开启验收](../experiments/2026-12-10-runtime-startup-default-on.md)。

2026-12-06资格更新：累计激活/step合同已通过Qwen3-32B TP4非fused新SAVE/LOAD与数值验收，但无新增收益，入口保持默认False；权重host路径及其他组合仍待GPU验收。见[实测](../experiments/2026-12-06-cumulative-schema-gpu.md)。

coordinator 通过有序私有 Pipe 提交同一计划，每次一个 RPC 在途。无采样的 `prefill_batch` 默认在各 worker 接收后返回 `queued` 回执，coordinator 可推进逻辑进度、前缀引用并准备一个后继命令，同时 worker 提交前向、GPU执行。`WorkerPipeline` 在前向末尾记录 owned-stream event；worker 接收下一条命令后，先 drain，再变更 VMM、attention plan、共享输入/workspace或关闭资源。显式开启`worker_prepare_overlap`时，仅DMA安全的host包及轮换槽prefill规划允许前移至drain之前（见下方）。COW引用的逻辑释放不允许越过该物理完成边界；最终结果完成后仍排出KV释放。任一 rank 异常整组失败，不发布未完成请求结果。

按用户要求已移除 `ParallelConfig.overlap_schedule` / `--overlap-schedule`，prefill流水成为默认行为。fastpath的greedy decode也默认接入一步前瞻：`Scheduler.submit_decode`将尚未回传的结果表示为`DeviceToken(slot,ticket)`，CPU规划后继step；worker回执携带上次已完成结果，`resolve_decode`补齐CPU token、判断EOS/上限并发布结果。有未决token的请求不被抢占重算；达到已知生成上限不再规划后继，提前EOS至多丢弃一轮已接收后继的结果。空计划、空闲、诊断和关闭均排空未决工作。

`TokenRelay`在Ready前分配两组`max_batch`大小的int64设备槽及rank0 pinned输出。执行流先把greedy结果写入本轮槽、异步D2H并记录完成event；后继在固定图输入填充后，以合并连续段的D2D复制替换设备token引用，再replay。CPU收集结果及穿插prefill不使设备引用失效，直到其两槽轮转代次过期；过期后使用已收集的CPU值。relay地址不进入图、不持久化，原图归档身份与Runtime v4不变。stats分别记录prefill/decode异步接收、总完成围栏及设备token复制计数；当前资格见[decode流水记录](../experiments/2026-12-07-decode-relay.md)。

当前 symmetric buffer、multicast、peer/signal 表在图前建立并纳入资源核对。push kernel 只嵌入 device 表地址，LOAD 绑定本进程 peer 内容，不使用旧 IPC handle。图、参数/输出 owner 保活至 drain/reset，图销毁先于通信资源释放。

GEMM/TP两块流水的`prefill_tp_pipeline`配置、CLI与生产实现已按用户要求撤回；历史合同与实验入口仅保留在[冻结记录](../experiments/2026-12-07-tp-row-pipeline.md)。

`prefill_segments`配置、CLI及MLP段图实现已按用户要求撤回；冻结合同与原始实验见[历史记录](../experiments/2026-12-07-prefill-segments.md)。

`decode_fastpath` 选择词表分片、残差、通信及 pinned input；`decode_fusion` 要求 BF16、fastpath、context≤256，并通过模型组合检查。`borrow_reduce_output` 限 TP4 fastpath，借用 row 输出只能存活到下一次 collective，必须由残差执行及时消费。它们是执行布局配置，不是恢复策略。

TP4 BF16非decode_fusion的fastpath在`PrefillExecutionPlan`两入口自动使用`collective.prefill_scope`：行投影结果直接借用`tp:buffer`，embedding输出仍独立；作用域退出恢复原`borrow_reduce_output`值，decode图策略保持原样。`prefill_row_output`合同版本1纳入原ExecutionResources digest，声明prefill阶段、有效行范围、残差/norm及后续投影消费、下次collective前失效和serial-worker-stream完成域。合同新增要求新SAVE；fastpath模型身份仍为`dense-decoder-v5-prepared-norm`，验收见[免复制记录](../experiments/2026-12-06-prefill-borrow.md)。

每 rank `rank_N/` 完成后原子发布 `complete.json`。格式 `ember-tp-v2`；执行布局 `batched-prefill-v1`；模型执行 `dense-decoder-v2-fp32-llama-residual`；具有 InitPlan 的后端使用 `restore_protocol=backend-init-plan-v3-batch-prefill`。身份或布局改变须新 SAVE，LOAD 禁止 capture 回退。完整 checkpoint 内容校验在服务外，配置/地址与实际 Runtime 身份核验仍在加载边界。

## 算子调用方资源

`ParallelConfig.operator_resources` / `--operator-resources` 扩展原 `ActivationArena`，同时使用原 `StepResources`。`dense_operator_plan` 声明公开输出的生产者、消费者和串行存活区间；`ArenaLinear`、`ArenaMLP`、`ArenaNorm`、`ArenaAttention` 将既有算子的 `out` 绑定到规划地址。QKV 的 V 存活到 KV 写入，Q/K norm 到 RoPE，attention 到行投影，gate/up 到 SiLU、SiLU 到 down。输入形状只改变视图有效范围，参数及原算子后端保留。

`activation_arena` 合同版本2与 `operator_resources` 版本1记录输出参数、形状、dtype、完成域、workspace plan digest及decode/prefill元数据映射。沿用原资源绑定、图租约和execution digest；开启需新SAVE，关闭时该配置字段从兼容身份中省略，原归档继续按原合同恢复。当前入口为BF16非decode_fusion FlashInfer fastpath，默认关闭；验证与覆盖边界见[专项记录末段](../experiments/2026-12-06-operator-resources.md)。

`ParallelConfig.shared_blas_workspace` / `--shared-blas-workspace` 要求TP4 `operator_resources`和合格128 MiB attention共槽布局。`compute_workspace_plan`在原计划添加32 MiB `blas.float`、统一完成域及256字节对齐；容量预算仍沿用原attention计划。`BlasWorkspace`在worker stream首次GEMM前通过离线构建库绑定原Torch/cuBLAS工作区缓存，后续GEMM使用原分派。`blas_workspace`合同版本1持久化Torch身份和库SHA256，进入execution digest；新SAVE、LOAD零capture。图reset可先清除缓存，关闭阶段只删除仍由本binding持有的条目，然后释放原workspace owner；同槽地址由原图租约保活。构建入口与验证范围见[绑定说明](../../runtime/compute_workspace/README.md)和[实验末段](../experiments/2026-12-06-blas-workspace.md)。

## 动态 KV、prefix 与调度

`ParallelConfig.elastic_kv` / `--elastic-kv` 在原非fused FlashInfer fastpath中使用固定VA的物理按需映射。`KVResidencyPlan`版本4声明`token-kv-layer-head-dim`连续布局、CUDA粒度、常驻group0及serial-worker完成域；目标32 MiB的slab按完整逻辑页和CUDA粒度对齐。`KVVirtualMemory`通过CUDA Driver绑定保留外部VA，每slab一个映射，原`[layer,token,head,dim]`接口由stride表达；映射改变不重建graph。Foundry通过已有`note_reserved_allocation`登记外部地址，完整布局与owner进入原ExecutionResources、图租约和SAVE/LOAD合同。

`KVResidencyPlan.description`增加`allocation_policy=pack-live-physical-groups-v1`并进入原归档digest。coordinator在全部rank确认几何后、请求入场前调用`BlockAllocator.configure_residency`，以schema的`blocks_per_group`建立`PackedFreePages`：位图优先选择有活页组的空位，再选择完全空闲组，group0常驻优先；无迁移、无逐token全表扫描。COW源pin释放前页不能回到空闲池。非elastic路径沿用FIFO；合同升级要求新SAVE。见[实现与GPU资格](../experiments/2026-12-06-kv-packing.md)。

`BlockAllocator`仅在逻辑页引用0↔1转换时通知`KVResidencyTracker`；请求、prefix及COW源复制pin共用原引用计数。coordinator把组级增量附于下一条有序RPC，worker在前次GPU操作完成后解除无引用映射、提交新增映射；完成迭代后也排出释放增量。仅常驻group0在owned stream上零初始化，保留padding与tensor基址。其余有效KV由模型写入或COW有效前缀复制生产，attention仅读取页表/末页长度指定区间；弹性KV恢复内容为`discard`，显式`zero()`仍供诊断调用。版本4合同需新SAVE；验证见[初始化精简](../experiments/2026-12-06-kv-initialization.md)。关闭顺序为GPU drain → graph销毁/unpin →资源合同关闭 →KV unmap/VA free →通信关闭。

`engine.kv_memory()`为空闲只读快照，保留prefix；`engine.trim_kv_cache()`要求idle，逐出prefix并回收无引用组。模型诊断临时提交所需页，完成后恢复原驻留集合。`ExecutionResources.residency`注册实际驻留查询，`memory_report.storage_bytes`按真实backing计数，`virtual_bytes`另报storage地址跨度；VMM页不进入Torch allocated。当前显式开启、固定Qwen3长上下文GPU资格及新SAVE要求见[映射成本记录](../experiments/2026-12-06-kv-mapping-cost.md)。

`ParallelConfig.auto_kv_capacity` / `--auto-kv-capacity` 开启 schema 预算转 KV：`capacity_plan.plan_kv_capacity` 对同一 workspace schema 编译独占与选定计划，差额除以 `kv_resource_specs` 的每 block 字节数，最多补足 `1 + max_batch × ceil(max_context/block_size)`，且不缩减 `num_blocks`。worker 在 KV 分配前完成规划，将同一 workspace plan 交给 ExecutionPlan；coordinator 用 `agreed_kv_capacity` 核对全部 rank 后以实际 blocks 构造 scheduler。`engine.num_blocks` 是实际容量。

完整 `kv_capacity`、实际 `kv_geometry` 与 workspace digest 纳入每 rank 归档兼容信息；LOAD 重新计算并匹配后才恢复图，不在运行中改变 KV 地址。Qwen3 TP4 的受控非 fused FlashInfer 形状新增 workspace 共享资格，后端文件哈希要求沿用；验证范围见[自动 KV 记录](../experiments/2026-12-05-auto-kv-capacity.md)。

`BlockAllocator.grow` 原子追加页，已分配 slot 不变；KV tensor 地址/逻辑尺寸固定，block0 保留 padding；elastic模式的物理backing按上述合同变化。入场只分配所需页，压力下回收未入选请求并重算历史，已提交 token 不再次采样或推送。

`ParallelConfig.device_memory_budget_mib` / `--device-memory-budget-mib` 在同一elastic路径启用预算驱动接纳，默认0。准备阶段将固定虚拟容量扩大至配置的batch/context需求；workspace节省账目仍单独计算。各rank完成最大prefill准备后，以设备实际占用扣除已驻留KV得到非KV开销，按最紧rank余量及schema的物理组粒度绑定共同KV上限。`PackedFreePages`限制同时存活组数；请求接纳按最大页需求扣除已完成共享整页，超出并发预算的请求留在队列。执行继续使用原有序RPC、COW pin、VMM增量和固定图地址。

预算模式的prefix索引记录物理组、缓存引用与访问年龄；仅当组内全部活页均由可逐出缓存持有，且没有组外后代时才直接整组逐出。按丢失页数与年龄选择可释放slab，不能释放整组时沿用LRU叶回收。

`trim_kv_cache(target_mib=...)`在idle边界回收到目标物理容量并保留其余prefix，无参数仍清空缓存；group0常驻。运行统计包含`admission_deferrals`、`reclaimed_kv_groups`及`memory_budget`。请求预算进入配置/归档身份，运行时绑定的slab额度不持久化；启用需新SAVE。验证见[预算与物理组回收](../experiments/2026-12-06-memory-budget.md)。

已有预算型elastic归档允许用`ParallelConfig.load_device_memory_budget_mib`／`--load-device-memory-budget-mib`在LOAD重新绑定物理额度，默认0继承保存的预算。覆盖字段仅允许LOAD且要求原`device_memory_budget_mib>0`，不进入兼容身份；原SAVE字段、KV虚拟几何和图合同保持。绑定仍按最紧rank的准备后非KV占用、设备总量、32MiB组粒度和保存VA上限取共同容量，不在请求热路径查询或改变地址。24→32GiB在[冷C64](../experiments/2026-12-09-kv-capacity-throughput.md)各一次LOAD吞吐+27.63%、实际峰值增加5.248GiB/卡；这是显式吞吐配置，流式间隔增大。预算是物理KV推导额度，不等同NVML整设备硬上限。

`PrefixCache.match` 至少留最后一个 token 重算 logits，只能 `publish` 已完成 KV。缓存/请求各持引用，LRU 叶节点回收或 clear 只释放对应引用。prefix 元数据不持久化到执行归档，LOAD 后为空。

chunk调度通过`PrefixCache.generation`感知新发布节点，在上一轮GPU完成后为未完成prefill的在途请求重新匹配；`match(after=processed)`仅统计实际跳过的新增token。仅当匹配超过当前进度时，`BlockAllocator.replace`先retain新页再drop旧页，更新请求页表与进度；沿用原COW及物理驻留增量。decode不重新匹配，缓存无新发布时跳过查询。验收见[在途前缀复用](../experiments/2026-12-06-prefix-refresh.md)。

`plan_iteration`在既有prefix刷新后建立当轮待产出内容表：键为processed、已完成整页ID及当前页前缀/待算chunk窗口token；选中的生产者只有在chunk完成会发布KV时登记。相同键消费者暂不分配或COW，下一迭代经原刷新获得已完成KV；不同键继续并行。最后prompt token逐请求独立执行，generated历史重算沿用原路径。生产者使用原protected及serial-worker完成域，表随本轮计划结束丢弃，无新增归档状态。见[去重实现与资格](../experiments/2026-12-06-prefix-dedup.md)。

`attach/retain/drop/copy_on_write` 共用引用计数。COW 将源请求引用变为 copy pin，并分配私有目标页；`PageCopy` 只复制有效前缀，全部 rank 完成后 coordinator 的 `complete_copies` 才释放源 pin。缓存逐出不能提前复用复制中的源页。

`Scheduler.plan_iteration` 返回不可变 `IterationPlan(decode,prefills,copies)`。分配完成后提交；副本在首批执行前复制一次，不捕获进图。decode 优先，prefill 轮转共享 `max_batch + prefill_chunk_size` 预算；单 chunk 不超过 chunk size。先逐出缓存，再回收未入选请求；选中请求受保护到迭代结束。

`PrefillExecutionPlan.batch` 展平 token、RoPE position、write slot 和最终采样行；FlashInfer query/KV indptr 隔离请求，一次 forward 完成投影/attention/MLP/通信。Torch 参考仅 attention 逐请求 SDPA。每迭代一个 `prefill_batch` RPC，通信容量为 `max(bucket, config.prefill_capacity)`，关闭跨请求合批时等于原 `max(bucket, max_batch + prefill_chunk_size)`。

默认流水调度覆盖无采样prefill与fastpath greedy decode。`ParallelConfig.prefill_decode_overlap` / `--prefill-decode-overlap`显式开启不同请求的独立prefill/decode提交：要求TP1或TP4、operator resources、chunked prefill；私有prefill stream、通信signal/buffer、activation及StepResources在Ready前绑定，复用原资源plan，原decode图地址保持不变。COW/VMM更新先于ready event，decode与prefill均完成后原worker围栏才允许下一次修改。同迭代一次RPC，decode ticket沿用原延迟回收，采样prefill正常返回实际结果；开启需新SAVE，默认关闭。[单轮LOAD](../experiments/2026-12-07-prefill-decode-overlap.md)吞吐+3.79%、每卡多174 MiB。

同forward的prefill/decode混合未接入。CPU中的设备token引用只承诺队列依赖，实际读取与释放仍受worker完成event约束。跨 batch 或冷/热前缀可以因 BF16 形状与舍入分叉，需独立数值审计；同配置 SAVE/LOAD 逐位一致不放宽。[多请求验证](../experiments/2026-12-05-prefix-batched-prefill.md)与[TinyLlama 修正](../experiments/2026-12-05-bf16-residual.md)分别记录其版本资格。


## 紧凑权重布局

`ParallelConfig.weight_packing` / `--weight-packing` 在meta模型阶段用 `WeightLayout` 声明唯一 `weights.storage` 和256-byte对齐参数视图；不同参数不重叠，tied权重复用原别名关系。原checkpoint loader直接写最终视图。`weight_layout`版本1持久化shape/dtype/offset及plan，进入execution digest；图销毁后解除根存储租约，计账按真实storage去重。开启要求新SAVE，关闭时配置身份不增加字段；执行热路径不查询schema。

默认关闭；CPU及Qwen3-32B TP4/C64新SAVE/两LOAD通过，单轮实际少224 MiB/卡、吞吐+1.74%。配置资格与单轮边界见[对照](../experiments/2026-12-07-weight-layout-load.md)。

`ParallelConfig.overlap_weight_loading` / `--overlap-weight-loading`在non-fused TP4 fastpath SAVE/LOAD中复用`WeightPipeline`：先分配最终模型存储，CPU线程填充两个64 MiB pinned host槽，主线程继续资源准备并消费分片；DMA event完成才复用槽。全部权重就绪、staging释放后进入原GraphManager物化；不改变权重地址或允许提前推理。开启进入原归档身份、需新SAVE，默认关闭；原fused InitPlan保持原样。[103 CPU与GPU验证](../experiments/2026-12-07-weight-load-overlap.md)通过，单轮LOAD启动少0.445s，吞吐/显存持平。

## Worker 准备流水（2026-12-07）

`ParallelConfig.worker_prepare_overlap` / `--worker-prepare-overlap`默认关闭，要求TP1或TP4/operator_resources/chunked SAVE/LOAD并进入归档身份。`StepResources.prepare_decode/prepare_prefill`只改host包，复用前等H2D event；设备上传仍在drain后，提前准备的decode强制追踪DMA。`WorkerPreparation`在独立stream轮换prefill attention整数/元数据状态，执行stream等待ready event；经安装后端hash及H20资格检查后共享原浮点scratch。decode图attention计划、VMM/COW、模型执行和结果完成边界不提前；这些执行态不持久化CUDA handle，Ready前重建。单轮GPU资格与限制见[实验记录](../experiments/2026-12-07-worker-preparation.md)。

## 整段 prefill 图（2026-12-07）

`ParallelConfig.prefill_graphs` / `--prefill-graphs`要求已有worker准备流水、prefill/decode独立并发及chunk≥max(128,max_batch)，默认关闭，进入原归档身份。`PrefillGraphs`为单请求chunk行、双请求chunk+max_batch行的非采样批次各建立两个固定FA3 wrapper；规划布局、设备元数据、私有通信与activation地址纳入原ExecutionResources。开启时提前创建prefill资源，再由GraphManager统一warmup/capture或build/handover；LOAD不capture，其他形状和采样保持原eager路径。

`WorkerPreparation`选择对应形状的下一槽，提前更新计划；`PrefillExecutionPlan.batch`等待ready并上传原输入包，再重放整图。prefill单独图池，decode保留原池；两者共享权重和受调度保护的KV，但不共用临时执行区。资源关闭前先销毁prefill图、解除原资源及私有arena/step图租约。短query自动FA2形状不纳入本轮图路径；实测资格与边界见[记录](../experiments/2026-12-07-prefill-graphs.md)。


## 页尾 prefill 图（2026-12-07）

`ParallelConfig.prefill_tail_graphs` / `--prefill-tail-graphs`默认关闭，要求`prefill_graphs`和page≤64，开启进入归档身份、需新SAVE。在原`PrefillGraphs`添加page×1/2/4/5形状（受batch和输入容量限制），各双槽；准备检查原auto后端与固定计划布局，选择时排除跨FA2/FA3边界和采样输入。原资源合同记录新增形状及计划，原GraphManager统一恢复，输入不补齐。四种page16形状已通过所选模型的完整输出验证，结果及边界见[记录](../experiments/2026-12-07-prefill-tail-graphs.md)。


## Prefill QKV 准备融合（2026-12-07）

`ParallelConfig.prefill_qkv_fusion` / `--prefill-qkv-fusion`默认关闭，要求非decode_fusion的BF16 operator_resources；模型绑定限制Qwen3、head_dim128及未缩放RoPE。`PackedAttention.prefill_chunk`在paged attention入口使用预绑定函数，直接读取packed QKV、生成独立query并按真实token stride写K/V；norm→RoPE保留BF16边界。无paged attention与decode保持原实现。配置及`prefill_qkv_prepare`合同进入原归档身份，需要新SAVE，原GraphManager/资源生命周期不分叉。所选模型验证、少量中间舍入差异及范围见[记录](../experiments/2026-12-07-prefill-qkv-fusion.md)。


## 非采样 prefill 末层裁剪（2026-12-07）

`ParallelConfig.prefill_kv_only` / `--prefill-kv-only`默认关闭，要求`prefill_qkv_fusion`及新SAVE。`prefill_batch`仅在采样行为空且有attention时启用末层提前结束；`ResidualBackbone`在末层input norm后执行原packed QKV GEMM和KV-only准备，不再执行末层attention/输出投影/MLP及最终norm。原准备kernel保持K/V公式与token stride，仅不启动Q head。混合采样、decode及单chunk诊断保持完整执行；退出边界加入原prefill准备合同，SAVE/LOAD路径保持。验证及启动回退见[记录](../experiments/2026-12-07-prefill-kv-only.md)。


## 跨请求合批与流水联合调度（2026-12-07）

`ParallelConfig.coalesce_prefill` / `--coalesce-prefill`默认关闭，要求`prefill_graphs`及其准备/并发依赖，开启进入归档身份、需新SAVE。`prefill_capacity=max(max_batch+chunk,min(4,max_batch)*chunk)`统一输入、activation与通信容量；原PrefillGraphs增加2/3/4个完整chunk形状双槽，按seed页表扩展capture诊断映射。LOAD恢复原归档资源，运行不capture。

`Scheduler.plan_iteration(coalesce_tokens=...)`只在不存在ready decode（包括DeviceToken）时扩大总token预算；每请求chunk大小、公平轮转与原prefix/COW/保护逻辑保持，不等待新请求凑批。有decode恢复原`max_batch+chunk`预算，保持decode优先、独立prefill/decode联合提交及原完成event。graph报告新增按形状重放计数。吞吐与等待资格见[实验](../experiments/2026-12-07-prefill-coalescing.md)。


## 采样 prefill 首 token 直连（2026-12-07）

`ParallelConfig.prefill_token_relay` / `--prefill-token-relay`默认关闭，要求greedy fastpath和chunked prefill；运行时策略不进入归档身份，无新增图或设备buffer。Worker对含采样prefill提前回执，`TokenRelay.capture_rows`把输出写入原双槽，联合命令按decode行数偏移追加prefill样本。总样本数受原max_batch限制。

`Scheduler.submit_prefill`把最终prompt位置登记为待完成采样，复用`submit_decode/resolve_decode`及DeviceToken代次管理；联合命令合并同一待完成计划。下一decode可直接消费首token设备值，EOS和最大长度在真实完成时处理，已接收的EOS后继不发布结果。worker完成event、VMM/COW、槽位复用和关闭协议保持原样。含预热的`prefill_sample_submissions`统计新增采样异步批次。验证与计时边界见[实验](../experiments/2026-12-07-prefill-token-relay.md)。
