# Prefill 融合 kernel：RoPE 查表与单 warp 均未取得明确吞吐收益

结论：累计末层裁剪及全部已有优化后，SAVE 预计算 RoPE 表的同配置 LOAD 吞吐 **85.813→85.923 token/s（+0.13%）**；单 warp 完整模型对照 **86.051→86.298 token/s（+0.29%）**。两项均未显示明确吞吐收益，不纳入主线；当前94份生产源码保持此前末层裁剪合格基线。冻结候选、归档和原始证据保留。

## 选择依据

已有 GEMM 分块和 MLP 段图实验没有净收益，整段图、QKV 准备融合及无消费者计算裁剪有正向趋势。本轮继续缩短图内路径，先尝试将各层重复的 RoPE 系数计算前移 SAVE，再检查融合 kernel 的线程布局。前者减少算术但引入查表读取；后者针对 head_dim=128，减少四 warp 归约与执行资源开销。

模型验收后，单 warp 的局部加速未转化为明显吞吐收益。下一优先级是用当前持久化图的时间线选择占比最大的算子或提交间隙；进一步通信/计算重叠需要先证明存在可隐藏的空隙，不直接重试已失败的 GEMM 切分，也不继续仅凭该准备 kernel 的局部计时调参。

## RoPE 查表：完整实验与撤回

SAVE 用原 Triton fast-pow/sincos 公式生成只读 FP32 `[4096,2,64]` 表，每 rank 2 MiB，持久化内容哈希与布局；LOAD 读取并绑定到原资源合同和融合 kernel，不重新计算。各 rank 的表放在归档根目录，避免提前创建 GraphManager 的 rank 目录。

沿用[末层裁剪配置](2026-12-07-prefill-kv-only.md)：Qwen3-32B BF16、TP4/C64、64×2048→32、context4096/page16/chunk128、24576 MiB 预算、240 物理 KV 组。此前累计优化全部开启；两组同候选源码，只切换 RoPE 表。h20 单调时钟采集 Popen→Ready 和同步生成入口→返回；单请求预热并清缓存后，每组一次 LOAD。

| 指标 | 累计基线 | RoPE 表 |
| --- | ---: | ---: |
| 输出吞吐 token/s | 85.813 | 85.923 |
| 整批生成 s | 23.866 | 23.835 |
| 进程→Ready s | 19.149 | 18.604 |
| 请求后 NVML MiB/卡 | 24445 | 24445 |

135 CPU 检查通过；局部 GPU 的 1/16/80/191/192 行、普通及 KV-only、非连续写槽、position4095、interleaved backing 均逐位一致。新 SAVE、两 LOAD 完整输出/28 个 decode 图/零 capture/EOS/缓存复用通过；图重放、执行量和 batch 分布一致。SAVE 启动21.341s、整作业48.524s。生产改动与新增测试撤回，冻结候选和原始证据保留。

## 单 warp：完整模型验收与结果

仅两份生产文件变化：`prefill_prepare.py` 的 `num_warps=4→1`，`model_adapter.py` 的原准备合同新增 `warps_per_head=1`，确保新代码要求新 SAVE；算术公式和 GEMM/调度保持。无需增加产品开关。

133 CPU 检查通过。上述五种行数及普通/KV-only GPU 检查通过 Torch 默认 BF16 容差；191 行 Q/K 存在舍入差异，其余本次样本逐位一致。192 行普通路径各捕获16次 kernel 调用，预热后各一次 CUDA event 测量 graph replay，除以16得到5.020/4.004 µs；没有逐 kernel 主机提交间隙。

首轮局部检查后，因GPU4–7在17:00–18:00属于其他用户而暂缓模型实验。用户随后要求继续；18:03重新查询自己的18:00–20:00有效预约并确认无GPU进程，使用原冻结源码完成一次新SAVE、四warp基线及单warp候选各一次LOAD。两版本仅上述两份文件不同，其余累计能力、配置和计时范围与RoPE对照一致。

| 指标 | 四 warp 基线 | 单 warp 候选 |
| --- | ---: | ---: |
| 输出吞吐 token/s | 86.051 | 86.298 |
| 整批生成 s | 23.800 | 23.732 |
| 进程→Ready s | 19.361 | 18.817 |
| 请求后 NVML MiB/卡 | 24445 | 24445 |

吞吐+0.29%，整批少0.068s，启动少0.543s。133 CPU、新SAVE及两LOAD完整64×32输出与既有fixture精确一致；每组各28个decode图检查通过，两LOAD零capture、EOS及缓存复用通过，无失败重测。每rank12个prefill图、727次重放、124592个图内token；batch分布及前缀命中/抢占/接纳延后0/0/627一致。SAVE单列：启动21.539s、整作业48.776s。Runtime/BLAS二进制前后哈希一致。

结论是局部改善存在，但本配置的模型级变化很小；不将单warp合入主线。当前94份生产源码经LF规范化与末层裁剪合格包一致，继续使用原四warp实现。复现驱动`experiments/run_prefill_warp.py`及`candidate`/`baseline`快照保留在服务器`/home/kanascale/Ember/experiments/runs/prefill-warp-20261207/`；该目录已有结果，再次实验应使用独立输出目录并遵守有效分配，不覆盖本轮产物。

## 证据

- RoPE 驱动/探针：`experiments/run_prefill_rope.py`、`probe_prefill_rope.py`；冻结源码在本地及服务器 `experiments/runs/prefill-rope-20261207/candidate.tar.gz`，SHA256 `bcd1e766d52f6f54416e42dfabbde446930adc8377228a134b038df1d7da2891`。本地证据 `experiments/results/prefill-rope-20261207/evidence/`；证据包 SHA256 `29fd51a680a2e0bc20aa86d6bec72b750fddcfd76aa0e1d827b636033e301cfa`。
- 单 warp 驱动/探针：`experiments/run_prefill_warp.py`、`probe_prefill_warp.py`；冻结源码 `experiments/runs/prefill-warp-20261207/candidate.tar.gz`，SHA256 `60f6363093e3db0afcacf5833e97e18ee747cf3c02750b6b0aefe2c678ce2b5b`。本地证据 `experiments/results/prefill-warp-20261207/evidence/`；证据包 SHA256 `3ed507b4f033208693744eaf7ea5167b775c26b6d5ac7892c1b8da464af0118e`。
- 模型验收证据另存本地`experiments/results/prefill-warp-20261207/model-evidence/`，包`model-evidence.tar.gz` SHA256 `113c22de6c34482452efb600ae835e35906806bde1b2e32dd7cdc6320738ed54`；原局部证据包保持不变。
- 基线源码包 SHA256 `350d480535af7702aae38500494f0b80b55f90987d381abf88c7c2e9775be6a8`；本地 HEAD `70450d2` 加累计未提交成果。服务器原工作区未覆盖，Runtime v4/BLAS 身份见 `identity.json`。实验均在 data 盘；局部检查及RoPE实验使用已有15:00–17:00预约；单warp模型实验使用18:00–20:00预约`r_328931e8913148d0801ba0816b2d0b3b`。两次均无新claim，任务进程清空，reserve保留。

适用说明：各组单次，RoPE的+0.13%、单warp的+0.29%及两轮约0.54s启动差额未证明稳定收益或因果；不将启动差额作为保留依据。局部−20.24%只对应192行普通准备kernel的单次graph计时，不能外推模型吞吐；191行存在舍入差异，完整模型验收比较输出token，未宣称中间张量逐位一致。单warp CPU驱动首轮调用漏传根目录，进入测试前报错；补参数后通过，未因此重跑GPU模型。RoPE及单warp脚本须配合各自冻结源码使用，主线不包含这两项候选。
