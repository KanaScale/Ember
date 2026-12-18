# EP 吞吐机制对照与融合 prefill 复测（2026-12-11）

Qwen3-30B-A3B BF16、h20 H20 GPU4–7、TP1×EP4、四条短提示各生成128 token。此前三框架对照为了缩短 Ember LOAD，将 `EMBER_EP_EAGER_PREFILL=1`；它使 prefill 退回逐块索引专家权重的 BF16 计算，decode 仍用 CuTe fused MoE。Nsight 图节点汇总显示这一模式下专家权重 `indexSelectSmallIndex` 与 BF16 copy 分别占 GPU kernel 时间21.3%和13.8%。SGLang 1.0.0 的实测日志显示 Qwen3 MoE 使用 Triton fused MoE；vLLM 0.35.0 的部署配置为 TP1×DP4×EP4。两者的请求分发、图准备和通信后端与 Ember 不同，因此先针对 Ember 已确认的 prefill 热点做消融。

同一服务器工作区、相同累计启动优化、同一现有 SAVE 归档，仅将 `EMBER_EP_EAGER_PREFILL` 从1切到0，LOAD 不重新 capture。融合 prefill 的独立一次测量得到 Ready10.431s、首次16 token 0.205s、四请求吞吐352.837 token/s、请求峰值19,779MiB/卡。先前启动优先配置为 Ready8.622s、首次0.353s、吞吐273.726 token/s、请求峰值20,049MiB/卡。融合 prefill 吞吐约高28.9%，代价为 LOAD Ready 增加约1.8s。融合组四路输出与此前完整 fused EP 基线逐 token 一致；与 eager prefill 组存在 BF16 路径造成的 token 分叉。

为单独量化 attention DP，在融合 prefill 下顺序运行旧 EP 与新 EP；两组各一次、服务源码不变、各自使用对应已验证的 SAVE 归档。服务器 `perf_counter_ns` 计时；聚合吞吐为512输出 token 除以四请求首发至最后完成的墙钟。

| 配置 | Popen→Ready | 首次16 token | 四请求吞吐 | Ready MiB/卡 | 请求峰值 MiB/卡 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整 fused EP4 | 10.333 s | 0.187 s | 328.001 token/s | 19,551 | 20,065 |
| fused EP4 + attention DP | 10.332 s | 0.210 s | 353.413 token/s | 19,265 | 19,779 |

attention DP 在吞吐优先配置下提升7.75%，Ready 持平，请求峰值显存每卡少286MiB；首次和四请求输出与旧 EP 逐 token 一致，四 rank LOAD 零 capture。与此前对照的 SGLang 621.068、vLLM 533.132 token/s 相比，Ember 当前仍为其56.9%/66.3%，剩余差距主要需要关注专家计算、跨 rank 合并以及调度执行间隙。单 GPU CuTe 战术探针的默认128 tile 与两个64 tile 分别为0.2025/0.2015/0.2037ms，未见值得接入的收益，探针代码已清理。

本轮没有新的生产路径改动。吞吐测试入口[配对脚本](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_dp_fused_prefill.py)明确关闭 eager prefill，记录命令、环境、身份、输出与显存；服务器原始结果在数据盘 `experiments/runs/ep-attention-dp-fused-matched-20261211/`，独立候选复测在 `ep-attention-dp-fused-prefill-20261211/`。GPU4–7 作业已结束、原 14:00–17:00 北京时间预约保留。

适用范围：每配置仅一次、单模型与四路短提示；不同框架吞吐来自此前各自版本和服务配置，不是本轮同步重新测试。融合/eager prefill 的跨轮比较用于选择趋势，不当作严格配对因果估计；该选择已存在于当前 Ember 实现，低启动与高吞吐不能同时引用为同一配置。后续通信优化需保持数值正确，先前 BF16 ReduceScatter 的 token 分叉版本未保留。
