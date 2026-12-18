# P72–P73 模型能力声明与服务计量

同一 MoE 实现改注册名后，专家拓扑、图回放和输出一致。服务入口统一按 HTTP 请求结算，隔离键在原生和兼容接口间生效。默认 C64 稳态约 1,898 token/s，P73 两次 Ready 分别比 P72 晚 199 和 88 ms。

[接口契约](../team/interfaces.md#模型能力声明与请求计量) · [原计划](../strategy/2026-12-18-architecture-after-p71.md) · [逐组数据与调度回执](../../experiments/results/capability-service-20261218/summary.json)

## P72 专家继承

H20 4–7，Qwen3-30B-A3B，INT8 专家、BF16 注意力，TP2 / EP4 共享行。仅改注册名为 `audit_experts`，配置引用同一组权重分片，直接复用适配器。原名复用 `precision-mixed-20261218/shared2/archive`，别名单独 SAVE 至 Ready 14.209 s。两组均启用 FlashInfer、权重重叠和 `EMBER_NONFUSED_INIT_PLAN=1`，C4、上下文 160、48 × 16 KV、预填充块 32。

| LOAD | Ready (s) | 请求到首 token (ms) | 稳态 token/s | 请求峰值 MiB/卡 |
| --- | ---: | ---: | ---: | ---: |
| qwen3_moe | 10.945 | 35.82 | 561.82 | 10,364.88 |
| audit_experts | 10.872 | 36.43 | 562.02 | 10,364.88 |

[专家探针](../../experiments/extension_groups.py)检查 SAVE / LOAD 的 8 token 探针。每组预热后测三批 4 × 64，取中间 128 token。两组均按两个逻辑分区归并，每 rank 桶 1 和 4 分别回放 7 和 252 次，图校验最大绝对误差为 0。每批 256 个 token 与原名、历史 EP2 一致。

## P73 服务入口

[真实 HTTP 验证](../../experiments/extension_http_metrics.py)使用 Qwen3-32B TP4。对同一 34 token 输入按 A、B、A、B 交替调用原生、SSE、原生、兼容接口，前两次未命中，后两次共复用 66 token。三次原生输出逐 token 一致。再提交一次超出 4,096 token 准入预算的请求，返回 429。最终 5 个请求、4 个成功、1 个拒绝、在途 0、输出 32 token，令牌预算原因计 1 次。首次探针把 SSE 换行当字面量，修正测试解析后重跑通过。

## 默认生成路径

[累计配置](../../experiments/feature_validation.py)使用 H20 4–7、Qwen3-32B BF16 TP4、新进程 LOAD、`service-20261217/archive-p17a`、32,008 MiB 规划预算、450 组 KV。开启执行映像、预填充 AOT、权重恢复重叠、融合归一化和按需 KV。5 条预热，128 条长请求各输出 1,024 token，取中间 65,536 token。Ready 和首 token 均从启动进程计时。

| 阶段 | Ready (s) | 首 token (s) | 稳态 token/s | 请求峰值 MiB/卡 |
| --- | ---: | ---: | ---: | ---: |
| P72 | 4.815 | 4.886 | 1,898.23 | 32,563.69 |
| P73 | 5.014 | 5.107 | 1,898.56 | 32,563.69 |
| P73 启动复核 | 4.903 | 4.971 | 1,898.32 | 32,563.69 |

各组有效并发约 64，133/133 条与 BF16 参考输出一致。上述 Dense、MoE LOAD 均零捕获、零抢占。三次 Worker 派发耗时为 77、77、82 ms，收到就绪回执时为 4.705、4.905、4.791 s。P73 首测各 rank 的通信就绪、预填充图就绪和权重就绪时间均较晚。

## 证据

h20 主工作区 `7d4aca8` 叠加各组未提交修改。原始数据在 `experiments/runs/capability-service-20261218/` 与 `experiments/runs/service-20261217/native-p19aext{declarations,metercheck,meterrecheck}-*/`。每组前后源码身份一致，7 次 claim 已释放。P72 CPU 291 项与 6 个子测试通过，H20 单卡补测 4 项数值测试通过。P73 扩展 CPU 回归 371 项与 86 个子测试通过，5 项跳过（4 项 GPU 和 1 项 Node）。

**范围**　别名 SAVE 时 Transformers 提示未识别自定义型号。GPU 验证覆盖上述专家和 Dense 路径，图文、混合、池化与 DP 的新增行为主要由 CPU 测试覆盖。C64 衡量默认生成，HTTP 用例验证功能。当前样本能定位启动差异所在区间，无法确定根因或认定启动无回退。混合投机优化保持暂停。
