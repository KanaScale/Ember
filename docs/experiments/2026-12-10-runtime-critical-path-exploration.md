# Runtime 冷启动关键路径与机制尝试

Qwen3-32B BF16 TP4/B64/context4096、GPU0–3，保留已验收的 InitPlan、tokenizer/worker 重叠、提前权重 H2D、权重期8/服务期4线程、提前 CUDA primary context 与 meta 预热。每条假设只切换被测项，在 h20 同机测 HTTP Popen→`/health` Ready、首次32 token、四请求32 token吞吐；每组一次，输出、四rank零capture和显存同时核对。各对照用同一生产源码和归档；直接 norm 二进制试验按新合同另做 SAVE，LOAD仍只与LOAD比较。

单次模型阶段诊断显示，rank0 设备就绪1.495s、模型就绪3.548s，其中 meta 构建0.138s、参数存储0.028s、`PreparedNorm`初始化1.586s；权重就绪7.246s。最值得压缩的是 norm 包初始化及权重读取/H2D的实际关键路径，继续微调 meta 模块创建或增加 host 并行空间有限。证据：`experiments/runs/runtime-model-stage-20261210/`。

| 尝试（原时序→候选） | HTTP Ready | 首次请求 | 四请求吞吐 token/s | 决定与关键证据 |
| --- | ---: | ---: | ---: | --- |
| safetensors 映射视图 | 8.923→8.820s | 1.651→1.910s | 418.42→405.01 | rank0 host准备2.142→2.957s；撤回。`runtime-mapped-weights-http-20261210/` |
| FlashInfer norm 导入提前与 meta/CUDA 并行 | 8.628→9.233s | 1.677→1.734s | 418.22→412.24 | meta预热0.990→3.034s，CPU争用；撤回。`runtime-norm-import-http-20261210/` |
| 双槽 reader→host copy→H2D 流水 | 8.425→8.725s | 1.776→1.738s | 419.39→411.90 | host准备2.517→2.134s，但生产者等槽0.318→1.846s；撤回。`runtime-weight-host-pipeline-http-20261210/` |
| 四槽同一路径 | 8.824→8.721s | 1.702→1.796s | 413.85→411.43 | 每rank临时pinned内存128→256MiB，实际权重就绪仅提前0.059s；撤回。`runtime-weight-host-slots-http-20261210/` |
| SAVE封存1.5MiB CUDA JIT norm二进制，LOAD直接绑定 | 8.726→8.925s | 1.763→1.147s | 423.09→421.95 | norm准备1.572→0.480s，但权重就绪6.998→7.299s，**生成文本不同**；撤回。候选SAVE 18.339s，证据`runtime-direct-norm-http-20261210-v2/` |
| 原 norm 后端延后绑定，与已启用H2D并行 | 8.625→8.627s | 1.702→1.876s | 416.10→415.74 | 输出一致，但norm绑定1.599→2.195s、权重流水3.332→3.793s；撤回。`runtime-norm-weight-overlap-http-20261210/` |

所有成功完成的同归档组均通过输出一致性、零capture和Ready/请求后显存核对；直接JIT候选的输出一致性断言失败，不能使用其较快的首次请求作为收益。候选源改动均已撤回，保留上一轮 `EMBER_MODEL_META_PREWARM=1`；本轮仅保留 opt-in `EMBER_MODEL_STAGE_PROFILE=1` 的启动阶段诊断计时。下一项高潜力建设应是 SAVE 确定**原 CuTe DSL norm 后端的精确函数与二进制身份**，LOAD 用轻量绑定绕开约1.6s的Python导入，同时保持相同图节点和输出。权重侧应先做阶段/带宽预算，若要超过现有重叠收益，需改变数据抵达最终参数地址的机制；简单增加线程或槽位无效。

适用范围：单模型、单配置、每项单轮对照，0.1s级差异不构成稳定收益；直接JIT使用不同归档和后端，不能作为原norm的同输出加速。所有本任务GPU进程已清空，14:00–17:00的既有预约按用户既定约定保留。
