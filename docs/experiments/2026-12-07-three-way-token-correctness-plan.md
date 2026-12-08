# 三组吐词正确性实验计划

状态：**计划与脚本已准备；尚未运行，没有新正确性结论。** 与[三组性能计划](2026-12-07-three-way-metrics-plan.md)使用相同 Qwen3-32B BF16、TP4、h20 GPU4–7、SGLang 冻结源码、原始 Foundry wheel 和当前 Ember 累计配置；正确性结果保存在性能实验输出根目录下独立的 `token-correctness/`，不复用性能测量过程或归档。

## 问题和判据

检验三件事：①同一引擎在独立启动后是否给出稳定的 token ID；②Foundry/Ember 的 SAVE 与独立 LOAD 是否逐 token 相同、LOAD 是否真的恢复图；③Ember 与普通 SGLang 在相同输入前缀下输出分叉的位置和原因。主单位是**完整有序 token ID 序列**，不是解码文本或编辑距离。固定 greedy、关闭 EOS 提前停止、记录 tokenizer 输入 ID、请求顺序与每条输出长度；文本只作为诊断。

严格门槛：普通 SGLang 两次 native 启动同场景同请求逐 token 相同；SGLang + Foundry 的 SAVE 对两次 LOAD、Ember 的 SAVE 对两次 LOAD，同场景同请求逐 token 相同；两条 SGLang 路径也应逐 token 相同。任何严格门槛失败都保留原始结果并停止“恢复正确”的结论。所有响应必须完整、无错误、长度与输入上下文符合配置。Ember LOAD 四 rank 的 `capture_calls/cuda_capture_calls` 均为 0；SGLang + Foundry LOAD 日志要有四 rank 各七图的恢复证据。

Ember 与普通 SGLang 的跨框架逐 token 一致率是诊断量，**不设为单独的正确/错误门槛**。对每条不同序列，只取首次分叉：那一位置之前两边输入历史相同，才能比较下一 token 的数值决策；分叉之后的自由生成是不同前缀，不再把每个不同 token 算作独立错误。独立 FP32 参考**始终**审五个自然文本控制 prompt 的首 token；若有分叉，再按场景选最多八个同前缀首分叉。报告 FP32 top1/top2 margin 及两边所选 token 的分数。若大 margin 分叉、异常输入长度或严格门槛失败，转入完整 logits/算子定位，不以“BF16 误差”直接放行；小 margin 分叉也只记为数值敏感，不能证明质量完全无损。

## 固定样本

| 类别 | 场景 | 意图 |
| --- | --- | --- |
| 页边界 | 15、16、17 输入，各 32 输出，C1 | 页尾、整页、跨页 |
| chunk 边界 | 127、128、129 输入，各 32 输出，C1 | prefill 切分临界 |
| decode | 128→128、既有 25→32 控制 prompt，C1 | 长 decode、历史近分数位置 |
| 自然文本 | 英文说明、数学、代码、中文各 32 输出，C1 | 不同词形和任务 |
| 调度/KV | C16 混合 128/512/1024/2048→32；C4 公共前缀 2048→32 冷/热两波；C64 独立 2048→32 | 合批、前缀复用、COW、压力 |
| 上下文 | C1 4064→32 | 4096 上下文末端 |

`prepare` 用同一模型 tokenizer 固定 prompt、输入 ID 和 SHA256；每条 `encode(decode(ids))` 往返检查，公共前缀至少 1536 token。各引擎按同一 case 顺序、同步 API 列表调用执行；每个冷场景之前调用自身清缓存接口，热场景直接重放前一组相同输入。逐请求输入长度与顺序、完成输出和图恢复身份进入原始 JSON。样本可发现本轮配置中的回归，不能替代通用语言质量基准。

## 流程与产物

1. CPU 离线生成 `fixture.json`，核对三组模型/代码/原始 wheel 版本。与性能实验共用配置样例，但输出位于其下的独立 `token-correctness/`。
2. 取得有效 GPU4–7 分配后，顺序运行：普通 SG native×2、SG + Foundry SAVE/LOAD×2、Ember SAVE/LOAD×2。每个进程独立启动并清理；Foundry 和 Ember 各生成新归档。记录每组的源码摘要、原 wheel RECORD、完整输出、日志与退出状态。只释放本次创建的 claim，保留 reserve。
3. CPU 分析 `summary.json`：列出每项严格门槛结果、各场景跨框架一致请求数和首分叉；导出 `divergences.json`。严格门槛不通过则整体为失败；无跨框架分叉只标为 `pass_internal`，仍需独立数值抽查。
4. 在有效分配下用独立 Transformers FP32/eager 模型对五个固定控制点和选出的**相同前缀**分叉做 teacher forcing，输出 top 候选和 margin；不得用一方自由生成的后续前缀冒充共同输入。必要时再取同前缀 Ember/SGLang logits 及算子证据。FP32 审计与服务吐词分开运行，不计入任何性能指标。

入口：[正确性编排与分析](../../experiments/three_way_token_correctness.py)、[单进程执行](../../experiments/three_way_token_correctness_arm.py)、[分叉 FP32 审计](../../experiments/three_way_token_oracle.py)。下列命令仅供后续在 h20 执行；**本轮不运行**。

```bash
python experiments/three_way_token_correctness.py prepare --config /path/to/three-way.json
python experiments/three_way_token_correctness.py run --config /path/to/three-way.json
python experiments/three_way_token_correctness.py analyze --config /path/to/three-way.json
python experiments/three_way_token_oracle.py --config /path/to/three-way.json --max-cases 8
```

适用说明：与历史 Qwen3 审计一致，BF16 近分数处的 greedy 分叉不能单凭输出差异判错，也不能单凭 FP32 top1 相同判定其余数值均正确。严格 SAVE/LOAD 对照只适用于固定版本、参数、输入及本次同步批形状；若调度实际形状不同，先用日志和执行计数定位。分叉数值审计只覆盖选中样本，未审分叉保持未定状态；EOS/取消另有功能测试，本计划聚焦固定长度吐词。脚本尚未经 h20 GPU 实跑，执行前须核对实际服务器环境和模型可用性。
