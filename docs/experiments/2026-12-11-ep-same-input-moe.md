# EP 同输入专家计算对照（2026-12-11）

结论：优先将已验证的64行CuTe tactic接入Ember的SAVE执行规划。当前FlashInfer0.7.4无需升级，同输入最慢分区91.793→53.089μs（−42.16%，局部1.73倍），四个分区输出均逐元素相同；SGLang Triton更快，但存在算术差异。生产路径未改，完整模型收益待验。

## 配置与数据

Qwen3-30B-A3B BF16首层，H20物理GPU4，4token、hidden2048、intermediate768、128专家/top8、每分区32专家。复用上一轮真实张量fixture，固定输入、top-k、分数和官方权重；四个专家分区在同卡顺序测量，各后端各一次计时组。CUDA Graph预热后，用同机CUDA event计100次replay的平均时间，排除读取/布局转换/JIT、router和跨卡通信。活跃路由10/10/8/4，活跃专家7/7/7/4。

| 本地专家路径 | 分区0 μs | 分区1 μs | 分区2 μs | 分区3 μs |
| --- | ---: | ---: | ---: | ---: |
| Ember环境CuTe0.7.4默认 | 91.634 | 91.793 | 91.697 | 62.967 |
| vLLM环境CuTe0.7.6默认 | 91.591 | 91.600 | 91.639 | 62.900 |
| vLLM环境CuTe0.7.6，历史T4 tactic | 52.916 | 53.135 | 52.873 | 36.614 |
| Ember环境CuTe0.7.4，同一T4 tactic | 52.971 | 53.089 | 52.918 | 36.614 |
| SGLang1.0.0 Triton本地专家 | 38.282 | 38.460 | 38.091 | 27.728 |

vLLM实测服务缓存的T4 tactic为`(64, ((64,64),1), ((64,64),(1,1),False))`，保留`use_fused_finalize=False`。配置来自原三框架实验使用的FlashInfer autotune缓存，原路径、SHA256与匹配entry已保存。两个CuTe版本默认计时几乎相同；显式使用同一tactic后两者再次相同。因此这组输入的主要差别是tile策略，而非FlashInfer版本。Triton最慢分区较当前Ember快2.39倍，较调优CuTe快1.38倍。

各CuTe版本/策略输出全部与Ember默认逐元素相同；对逐专家FP32参考的相对RMSE为0.224%–0.263%。Triton对FP32为0.244%–0.374%，对Ember默认为0.302%–0.432%，最大绝对差0.0009765625，未宣称逐元素等价或全模型正确性通过。

7个活跃专家的三个分区虽然路由数10/10/8不同，但耗时相近；4个活跃专家的分区明显更快。这与小批量下专家tile的有效工作量和填充效率相关的解释一致。结合此前稳定trace中GEMM耗时差与归约到达差0.99936的相关性，应优先缩短本地专家计算，随后再评估通信；不把AllReduce等待当作独立可消除成本。

## 后续接入与证据

下一步只对当前已验收的4-token EP decode形状绑定该tactic，在SAVE生成新归档，LOAD直接恢复；保留fused prefill、attention DP、设备relay及累计启动优化。先验完整输出/零capture，再各一次配对LOAD测端到端请求吞吐。Triton保留为后续候选，不与tactic接入同时改变数值路径。

入口：[runtime_ep_same_input_moe.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_same_input_moe.py)。服务器数据盘`experiments/runs/ep-stable-decode-diagnosis-20261211/`新增五组JSON/log/output、`cross-backend-output-check.json`、`vllm-t4-cache-evidence.json`、`gpu-identity-after.json`、`gpu-cleanup.json`。fixture SHA256为`c9809a5f7a00167ed3b150cc9c17808ac696d19e516f947c039b89160de8bbba`。Ember/vLLM/SGLang分别使用原独立环境，Torch2.14.1/2.14.0/2.14.1；FlashInfer0.7.4/0.7.6.post1/0.7.4。

SGLang独立探针两次初始化失败分别缺exec配置和tp_group声明，均在计时前失败；补齐正式ServerArgs发布及本地无通信group后成功，失败日志保留。未修改SGLang库或Ember生产实现；服务器HEAD仍为`b95805039828cc7091abbbb8705f81e63eac64b3`，既有dirty保留，三份关键生产源码SHA256前后相同。

本轮仅使用GPU4，claim `c_8fe7ffae3b6347beaac29e390c3a2036` 已释放；后半程使用已有GPU4–7 reserve `r_0d3533c3d3e8469d9053e5ed55559217`（12月11日20:00–21:00北京时间），其与12月12日10:00–13:00原reserve均保留。结束时scheduler监控确认GPU4–7无进程。

边界：单层单输入局部诊断，每组一次；fixture来自此前真实prefill张量的四行，CPU FP32 router固定路由，并非trace当时的decode路由。固定输入图重放不代表48层工作集、分布式等待或完整模型吞吐；输出逐元素一致仅限当前fixture。未运行新SAVE/LOAD、未取得整模型加速结果，不将1.73倍局部收益外推到服务端。
