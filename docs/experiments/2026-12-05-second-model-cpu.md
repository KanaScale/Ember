# 第二模型接入：等待 Llama 权限期间的 CPU 准备

## 有界计划与验收标准

用户的 Llama 3.1 8B 权重申请尚待审批，本轮推进不依赖下载的模型适配。只使用现有依赖、随机小模型和 CPU；CUDA_VISIBLE_DEVICES 为空，不申请或使用 GPU，不绕过模型访问限制。

主要变量为模型实现从 Qwen3 专属结构抽取为共享 dense 模型/TP loader，并增加 Llama 无 Q/K Norm、静态分频段 RoPE 和多个 EOS。假设：该拆分保留 Qwen3 数学路径，Llama logits 与独立 Transformers 参考在 FP32 rtol=2e-5、atol=2e-6 范围内一致；缓存共享/尾页复制与 ragged batch 不串请求，TP2/TP4 切分和词表 padding 正确。

验证包含：默认/llama3 RoPE、非连续物理页、位置跨8192至65535、增量decode、已有prefix的batched prefill、真实gloo多进程TP2/TP4、稳定权重及RoPE地址、全部EOS完成路径。失败先定位，不用放宽误差预算换通过。无吞吐计时，不宣称GPU/真实checkpoint正确。

参考公开官方实现：[Transformers Llama](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)、[RoPE](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py)。实际独立oracle固定服务器已安装Transformers 5.19.0、Torch 2.14.1+cu130，保存其源码SHA，不升级依赖。

## 实现边界

- `models/dense.py` / `dense_tp.py` 共用计算与权重分片；`qwen3.py` / `qwen3_tp.py` 保留现有入口。`LlamaTPAdapter` 注册第二种模型，无新增实验开关。模型前向不导入Transformers。
- Llama省略Q/K Norm；Llama3频率在初始化时按高/中/低波段生成FP32缓冲，prefill/decode共用。scaled RoPE不调用当前只支持默认频率的FlashInfer入口。
- Llama暂不支持Qwen3专用decode_fusion，在启动worker前明确拒绝；通用attention、packed projection和词表TP已接线。Llama没有获得免forward InitPlan资格，SAVE/LOAD沿用通用生命周期，真实GPU恢复待验收。没有修改Runtime或融合CUDA内核。
- `StopTokens`读取generation_config优先的全部EOS，入场时冻结为请求tuple；tokenizer EOS变更继续作为已有诊断覆盖方式，None可用于固定输出长度。EOS不进入图执行身份。
- 新model_execution=dense-decoder-v1进入TP归档身份，拆分后必须新SAVE。旧版Qwen3 GPU成绩仍属旧源码，不归给此次重构。


## 结果与首轮失败定位

最终83项CPU测试82通过、1因Node.js缺失跳过。新增独立HF Llama覆盖default/scaled RoPE、无Q/K Norm、非连续slot、0/8191/8192/32768/65535位置、真实gloo TP2普通packed与TP4词表切分/延迟residual、词表padding、两请求共享prefix后分叉COW及ragged batch。稳定地址检查使用BF16参数物化，确认RoPE仍是FP32且填权重不替换storage；这不是BF16执行精度验收。新多EOS检查覆盖配置优先级、显式null、诊断覆盖、协调器入场冻结以及decode/chunk/full-prefill三个完成路径。

第一轮出现2项failure、5项error：2个普通Llama子测试及TP2/TP4子测试的误差最大约0.4；实际是参考对跳跃position_ids自动推断packed序列。独立debug对照仅替换HF mask，逐步最大误差从0.3954/0.2893/0.4327/0.3482降到约1.3e-7；最终显式lower-triangular additive mask表达本fixture的单序列因果关系。没有改模型数学或放宽原FP32阈值。另1项worker bootstrap错误来自runner未将快照路径传给子进程PYTHONPATH；2项旧fastpath测试仍直接构造已分层的GraphManager，改为DecodeExecutionPlan并设置native_decode属性。所有首轮日志与快照保留。

额外以本轮改动前的Qwen3源码作为受控参考，7步decode和2chunk的完整logits、所有KV逐位相同，9个位置最大误差均0。旧源码SHA为fdd79f0a25d8d80ade132b33660bd4e27b3f07cb5321e2be56ff92eb8d2cac1e。现有Qwen3 TP2/TP4、prefix/COW、图恢复CPU合同及loader回归同时通过。

独立参考实际源码SHA：Transformers modeling_llama.py为affc6a4ab36b562a6b4c90b84c4e7939c5417a69ad7bd37e858be5583f189830；modeling_rope_utils.py为ca1038b2f550a72a90ade70585b2e1f033a1440ba1ef7f2d627665ea3c064a7f。没有升级依赖。执行快照353文件，source-final-sha256.json核对；修改前源码也保存，现有dirty成果未清理、未提交。

服务器证据位于 `/home/kanascale/Ember/experiments/runs/second-model-cpu-20261205`：source/source-final分别为首轮/最终，cpu.log/cpu-final.log、summary.json/summary-final.json、debug-reference.log、qwen-before-after.json保留完整过程；本地证据根为 `experiments/results/h20-2026-12-05-second-model-cpu`。全程CUDA_VISIBLE_DEVICES为空，随机checkpoint由本地HF构建、Hub离线，不占GPU、不新建claim或更改reserve。

## 尚未完成

真实Llama 3.1 8B checkpoint加载、BF16 GPU精度、FlashInfer scaled-RoPE通用路径、TP通信、原生SAVE/LOAD与性能尚未验证。当前只有TP入口新增Llama适配，旧单GPUEngine仍为Qwen3。免forward InitPlan仅原Qwen3合格组合，Llama走通用warmup生命周期；后续若要扩展资格应新SAVE并完成GPU验收。改动后的Qwen3同样需要新SAVE及GPU回归，不能把此前GPU数据直接当作本次重构验证。
