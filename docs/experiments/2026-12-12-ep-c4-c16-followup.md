# EP C4 回退与 C16 接纳优化（2026-12-12）

结论：修复十六槽配置下 C4 无谓执行四行本地图的问题；C16 与 SGLang 的主要差距来自 Ember HTTP 默认仅 5 个等待连接，使 16 条并发请求拆成两轮。增大接入队列并对大突发延长空闲接纳窗口后，Ember C16 从 967 提升至约 1785–1805 token/s；同时段 SGLang 复测为 1802，基本追平。原有启动、专家、路由、输入、KV 与图优化全部开启，复用原十六槽 SAVE 归档。

## 配置与实测

Qwen3-30B-A3B BF16，H20 GPU0–3，TP1×EP4，context4096，最多16条常驻请求。C1/C4/C16 均为不同提示、每条128个输出 token；吞吐以服务器本机首提交至末完成墙钟计算。LOAD 复用 `ep-max-requests16-v3-20261212/archive-ep16`，四 rank 零 capture。SGLang 1.0.0 使用 TP4/EP4/attention DP4、`--max-running-requests 16`、每 rank decode 图最多4行；默认 overlap schedule 启用，无 DeepEP 或 EPLB。

| Ember LOAD 阶段 | Ready s | C1 | C4 | C16 |
| --- | ---: | ---: | ---: | ---: |
| 十六槽原实现 | 10.326 | 169.074 | 530.335 | 967.080 |
| 按活跃行选图 | 10.326 | 182.055 | 646.644 | 975.536 |
| 再增 HTTP backlog 至128 | 10.325 | 181.447 | 648.188 | 1718.289 |
| 固定 10ms 接纳窗口 | 10.226 | 180.188 | 624.986 | 1805.487 |
| 保留：5ms 基础、大突发最多10ms | 10.325 | 178.245 | 618.482 | 1789.486 |
| 保留配置异常复测 | 10.327 | 181.607 | 638.666 | 1784.386 |
| SGLang 同时段复测 | 228.875 | 185.724 | 622.991 | 1802.412 |
| 最终代码旧四槽归档 | 10.226 | 180.027 | 638.989 | 666.358 |
| 最终代码十六槽归档 | 10.326 | 180.093 | 629.471 | 1806.378 |

吞吐单位为 token/s。原四槽 Ember C4 为648.046；仅按活跃行选图后的646.644及扩大 HTTP backlog 后的648.188均回到原水平。最终代码两归档顺序配对 C4 为638.989对629.471，十六槽低1.49%，已消除原18.2%回退的绝大部分；四条输出逐 token 相同。自适应版本 C4 独立两次618.482/638.666，仍需结合测量波动判断小幅余差；接纳逻辑对四请求保持原5ms窗口。C16 自适应两次差0.29%；最终配对1806.378，与同时段 SGLang 的1802.412持平。SGLang 先前独立一轮1873.875，同配置复测1802.412，说明近5%的单次差距不稳定。

## 原因与实现

十六槽固定每 rank 四行，旧 coordinator 在 C4 也发送四行哑任务，导致专家层处理全局16行并切换到较慢的 CuTe 路径。现在每步按实际请求的最高本地行号选择1/2/4行图；四请求重新使用原生四行小专家路径。测试覆盖 max_batch 4/8/16 的桶选择。

十六并发的原请求时间线显示，协调器只接入两个八请求波次：254次 `decode=8`，完整 C16 墙钟约2秒。扩大 `ThreadingHTTPServer.request_queue_size` 的5个默认等待位至128后，接入15条请求；C16 提至1718。延长接纳至10ms后，一次接入全部16条，127次 `decode=16`，墙钟1.134秒。保留的自适应策略只在已收到至少半个容量的大突发时延长5ms，总接纳仍有界；C16 一轮执行，C4保留5ms基础窗口。

单输入16行真实专家 fixture 上，Ember CuTe 64行 tactic 的四个本地专家分区图耗时71.6/89.2/115.9/98.7μs；SGLang Triton 为54.0/68.5/80.7/70.4μs。CuTe 的 tile/N 调参未改善：rank0当前71.8μs，N128约71.8μs，128行 tile约126.9μs。原 Nsight 十六行图约7.1ms、图间约2ms；专家、归约与图外发布仍有进一步空间，但此次无需改模型 kernel 或重做 SAVE。

## 数值与证据

C1/C4 输出与此前合格配置逐条一致。完整16请求批形与旧两批八请求的输出有 BF16 贪心分叉；其中首 token 分叉的一条，两个候选 logits 为20.500/20.375。相同16请求批形在固定10ms与两次自适应运行中，全部16条完整输出逐 token 一致，所有请求均产生128 token；与 SGLang 复测相比，16条中4条完整解码文本一致，其余多为后续 token 分叉。最终四槽/十六槽配对的 C1/C4/C16 各1/4/16条输出逐 token 一致，服务端身份除预期的归档 SHA 外保持稳定。39项相关 CPU 测试和6个原桶子测试此前通过；最新服务端 `tests/test_tp_engine.py tests/test_expert_parallel.py` 共32项通过。每组记录实际命令、环境、原始请求、profile、前后源码身份和作业清理，GPU claim 用后释放；数据在数据盘 `experiments/runs/ep-bucket-capacity-v1-20261212/`、`ep-http-backlog-v1-20261212/`、`ep-http-window10-v1-20261212/`、`ep-http-adaptive-v1-20261212/`、`ep-http-adaptive-v2-20261212/`、`ep-sglang-c16-repeat-20261212/`、`ep-c4-final-pair-20261212/`。失败的原生16行小专家实现 C16仅548.407 token/s，已完整撤回，证据留在 `ep-small16-v1-20261212/`。

服务器 HEAD `b95805039828cc7091abbbb8705f81e63eac64b3`，测试代码为 dirty 工作区；最终 `tp_engine.py` SHA256 `f4cac8ca3d0453d31455e60f460d2b6db50112e5e848d721993eba6b42d6a0df`，`cli.py` SHA256 `b879f4f16274b015bb576fad7101e0380896465a8b3cfa3f385b8e09537b7429`，归档 `complete.json` SHA256 `3dac8620b96837a240ca90b2ce7ef94faf152b4d3c39701be9803f4ac6baf1d8`。实现见 [tp_engine.py](../../ember/engine/coordinator.py)、[cli.py](../../ember/entrypoints/cli.py)；实验脚本见 [桶选择](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_bucket_capacity_ab.py)、[HTTP backlog](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_http_backlog_acceptance.py)、[自适应接纳](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_http_adaptive.py)、[最终配对](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_c4_final_pair.py)及[审计](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_c4_pair_audit.py)。

边界：各测量主要为单次运行，C4及SGLang因异常/差距追加一次；SGLang与Ember为同一时段顺序进程，近1%差异不足以判定稳定排名。自适应窗口在8–15个请求且未补齐时可能多等最多5ms，该并发档尚未单独测量。BF16完整批形输出虽可重复，仍未证明与独立高精度参考逐 token 一致；上述首 token logits 仅说明该条分叉接近，不代替全16条数值审计。旧八请求波次与新完整批形不同，逐 token 审计应在固定批形内比较。最终配对驱动最初把预期的归档 SHA 变化误判为源码漂移，在两组服务测量均完成后退出；后处理审计证明仅归档 SHA 变化，驱动已修正。
