# 有界物理 KV 预映射稳定 decode 尾延迟

2026-12-08：**已实现并保留预算内物理KV前瞻映射。** 在全部既有优化上，沿用短单请求/热前缀C16各一次LOAD。C16稳定P99 17.191→10.333ms、全段P99 19.452→10.554ms，吞吐1452.343→1502.977 token/s（+3.49%）；短请求持平，峰值显存不变。诊断确认第32token附近的新增映射已前移至入场前几步，稳定decode段新增映射为0。

## 假设与实现

前轮记录将共同停顿定位到物理KV更新，四rank曾耗时8.56–10.50ms。假设：保持逻辑页、chunk和图执行形状不变，只在进入decode时提前提交少量未来物理backing，可以减少中途映射尖峰。

- `PackedFreePages.lookahead_groups`按实际分配顺序预览未来所需物理组，扣除live组空洞，最多4组，受原`max_groups`约束；不修改free位图、逻辑页所有权或分配顺序。
- `Scheduler.decode_lookahead_groups`按当前活动请求的剩余需求及64token窗口估计页数，仅对已有物理预算模式生效。采样prefill或首个采样单token命令准备时，coordinator将预览结果交给原KVResidencyTracker。
- tracker新增暂存的物理组预留，与实际页引用共同决定原commit/release增量。实际活页优先，预算不足时先撤销无引用的预备组；idle、EOS完成后的排空与显式trim清除未使用预留。worker仍先drain，再执行原VMM更新。
- 没有新CLI开关、GPU算子或独立执行路径。固定VA、图资源/合同、KV内容的write-before-read规则保持；这是运行期物理驻留策略，**直接复用原归档，无需新SAVE**。本配置每组32 MiB，最多预备128 MiB，已包含在原物理预算内。

## 配置与正式LOAD

Qwen3-32B BF16/H20 GPU4–7/TP4；短请求C1/128→128，热前缀C16/2048→64（先重复一波），沿用原fixture、累计优化和240组物理预算。基线为 `decode-gap-20261208/candidate`，双方使用 `decode-prepare-20261208/results/ember-archive`。h20同机单调时钟采集HTTP/SSE；正式组无时间线插桩，诊断另跑。

| 指标 | 短请求 基线→候选 | 热前缀C16 基线→候选 |
|---|---:|---:|
| 吞吐 token/s | 116.412→116.579 | 1452.343→1502.977 |
| 稳定间隔均值 ms | 8.466→8.452 | 9.954→9.768 |
| 稳定间隔P95 ms | 8.580→8.503 | 10.144→10.133 |
| 稳定间隔P99 ms | 8.763→8.579 | 17.191→10.333 |
| 稳定最大间隔 ms | 8.819→8.779 | 17.502→10.640 |
| 全段间隔P95 ms | 8.586→8.525 | 10.239→10.176 |
| 全段间隔P99 ms | 8.763→8.692 | 19.452→10.554 |
| 全段最大间隔 ms | 8.819→8.779 | 24.420→22.929 |
| TTFT均值 ms | 24.212→24.046 | 59.713→57.350 |
| 启动至Ready s | 19.548→19.437 | 19.352→19.444 |
| 请求期峰值显存 MiB/卡 | 16901→16901 | 17573→17573 |

短请求吞吐+0.14%，主要指标持平。C16稳定段P99下降约40%、全段P99下降约46%；稳定最大间隔从17.502降到10.640ms。全段最大值22.929ms发生在部分请求的第1→2个token间隔，入场阶段仍有尖峰。平均TTFT没有增加。

正式C16两版prefill chunk数均96、prefix命中token均56692、COW均29、无抢占；完整batch分布因并发入场有小幅变化。两版正式波前后映射组均20，均新增/释放2组，累计峰值KV均704 MiB/卡；本次改变的是提交时机，并未增加映射总量或测得的显存峰值。

## 映射诊断与正确性

C16前后各一次诊断LOAD，四rank一致：基线新增group20位于序号3，group21位于序号35（位置约2080–2081）；候选将两组分别前移到序号2、3（位置约2048–2049）。稳定区间2056–2102内，每rank新增映射次数**1→0**；两版完成后均释放group20/21。本轮基线诊断的代表rank中段更新约0.688ms，未重现此前10ms driver尖峰，但证实该更新边界已经移出中段。

- 53项CPU检查通过：预览不分配逻辑页、预算上限、实际活页挤出spares、预映射复用及释放、三轮请求周转的计划一致性，以及prefix、relay、worker准备。新增测试与原实现共用资源路径。
- 四次正式LOAD、两次诊断LOAD全部token与原fixture一致，四rank均零capture，原25图/rank恢复通过。正式每组额外验证EOS提前结束与target/full trim，最终仅group0驻留。
- 94份最终生产Python源码与本地逐字节一致；相对上轮仅 `kv_cache.py`、`kv_page_pool.py`、`kv_residency.py`、`scheduler.py`、`tp_engine.py` 五份增量。原SG、Runtime、模型config/index身份与原实验一致，stock校验通过。服务器原dirty checkout未覆盖。

[实验驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_kv_lookahead.py)、[验证服务器](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/kv_lookahead_server.py)、[诊断驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_kv_lookahead_diagnostic.py)、[指标分析](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/analyze_kv_lookahead.py)、[CPU检查](../../tests/test_kv_residency.py)。本地[LOAD指标](../../experiments/results/kv-lookahead-20261208/load-analysis.json)、[映射边界](../../experiments/results/kv-lookahead-20261208/mapping-analysis.json)、[源码身份](../../experiments/results/kv-lookahead-20261208/final-identity.json)、[CPU日志](../../experiments/results/kv-lookahead-20261208/cpu-tests.log)、[最终GPU状态](../../experiments/results/kv-lookahead-20261208/scheduler-after.json)。

服务器根目录 `/home/kanascale/Ember/experiments/runs/kv-lookahead-20261208` 落data盘；最终源码 `candidate-source.tar.gz` / `candidate`，SHA256 `f1d99a8577a3296c9fba5cb00d7a247e59b8ebf765c1eac48624969c2f65aa3f`。轻量证据包SHA256 `8adf8e26a878e2a93de0f3d76220793907e5edd824d5d1fc19527592f8b0e37e`。使用GPU4–7两个有效claim `c_00512dcd26db4945978c052bf0553892`、`c_631ac31892604425b7f2358631ecb587`，均在作业清理后释放；原14:00–18:00 reserve保留。

下一步若继续稳定尾部，优先拆解入场阶段第1→2token的合批/采样prefill等待；本轮不再增加预映射量或扩大配置矩阵。

适用说明：每组一次LOAD，当前两场景趋势，不能承诺任意负载的尾延迟。64token/最多4组前瞻有边界，长生成、持续混合入场或预算压力下仍可能中途映射；不改变未启用物理预算的路径。全段最大间隔仍约22.9ms，未宣称消除所有尖峰；诊断插桩改变时序，吞吐增幅还包含入场batch差异，未对每项贡献作独立归因。物理预留是运行期请求预算中的短暂驻留，不持久化为图资源或逻辑页分配。
