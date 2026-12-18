# 累计 schema 优化 GPU 验收

假设：在已验证 workspace/自动KV/fastpath 基础上，激活arena与step资源可减少常驻显存，并保持模型输出、持久化和请求吞吐。唯一主要变量是累计arena路径关闭/开启；两组使用相同源码与Runtime。

配置：Qwen3-32B BF16 TP4，H20 GPU4–7，batch/context64、page16、chunk128，40基础KV页自动扩到257页，C16、25输入/32输出。原非fused执行路径；每组新SAVE/LOAD各一次，先全bucket图/eager、资源污染、teacher/chunk logits与SAVE/LOAD输出检查，再测一次LOAD批量吞吐。计时全部在h20单调时钟采集，分别记录进程→ready与API构造→ready；显存使用GPU4–7外部快照及资源账目。

版本：生产源码使用 `step-resources-20261205/cpu-final`，此前76 CPU通过；本地逐文件核对。Runtime沿用已验收v4，实际文件SHA/命令/解释器在运行目录记录。实验入口只修正显存设备筛选以遵循当前CUDA_VISIBLE_DEVICES。

停止：正确性失败停止该组性能测量，保留原始输出；异常定位后才重测。同一假设两次失败且无新信息停止。有效预约 `r_196bc402728349f6b0b208a1b6f60459`，北京时间2026-12-06 10:00–13:00；只清理本任务进程，保留reserve。

## 结果与决定

**累计arena通过本配置GPU正确性与SAVE/LOAD；没有取得新增收益，不默认启用。** 四组均一次完成，未重测性能。

| LOAD指标 | 保留原优化、arena关闭 | 累计arena开启 | 变化 |
| --- | ---: | ---: | ---: |
| C16输出吞吐 / token·s⁻¹ | 1140.389 | 1143.602 | +0.282% |
| 批量512 token完成 / s | 0.448970 | 0.447708 | −0.001261 |
| 每GPU显存 / MiB | 17239 | 17257 | +18 |
| API构造→ready / s | 18.668770 | 18.956879 | +0.288109 |
| 进程→ready / s | 18.726113 | 19.014156 | +0.288043 |

- 正确性：两组四rank全部七bucket图/eager一致，污染float workspace、activation及step输入后不变；跨组graph logits hash、固定teacher/chunk logits、16条完整生成均相同；各组SAVE/LOAD一致，LOAD四rank均零capture。
- 显存归因：新arena实际固定存储7,372,800 B，输入device存储减少34,272 B；注册设备资源净增7,338,528 B。实际Torch allocated净增7,336,960 B（6.997 MiB），reserved增20 MiB，外部device used增18 MiB。新增arena几乎全部成为额外常驻分配，未看到其他分配相应缩减；原分配池已有复用，510 MiB独占声明总量不能解释为可回收预算。
- 决定：保留已通过GPU正确性的实现和合同，`activation_arena`继续默认False；本轮停止测量。后续若继续优化，优先研究如何让schema约束现有分配池并证明实际可回收字节，不以静态槽位压缩比推动默认化。
- 来源：生产文件与本地当前`ember/`及76 CPU快照逐文件相同，源包SHA `d1e39e66f8d4428684d914f058375532b51ce63f109e8cde4f89905af23c69cf`。Torch2.14.1+cu130，FlashInfer五文件资格匹配；v4 hook SHA `e011175215eac81c15029dd6a6d4dbc8b613887adb2263494931b0784ee16adc`，ops SHA `61afdcf610d3ef3d44835b78c794736e8e58d5e372977f02918010a5be9a72e2`。
- 证据：h20 `/home/kanascale/Ember/experiments/runs/schema-cumulative-20261206/`；本地 `experiments/results/schema-cumulative-20261206/` 保存原始summary、workers日志、命令、身份和scheduler状态，证据包SHA `60369b3279c38c1e6b083d3ad2c5970858ec092653568241b3a5ae39d445d3d9`。测量入口[API](../../experiments/compare_current_stock_api.py)、[有界驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_cumulative_schema_validation.py)。GPU4–7结束无残留进程，无本任务claim，reserve保留；服务器主工作区未覆盖。

限制：固定模型/配置每组一次，+0.282%吞吐不能视为稳定改善；这是累计arena整体对照，未单独分摊激活与staging开销。当前配置不走fused InitPlan权重流水线，不能给其host缓冲回收或其他fused/borrowed组合赋予GPU资格。显存表使用预热并清前缀缓存后的同机外部快照；Torch账目为相同诊断边界。没有算子profile，其他分配未下降的具体主导张量尚未隔离；未清磁盘/JIT缓存，启动是LOAD而非包含SAVE准备的首次部署。
