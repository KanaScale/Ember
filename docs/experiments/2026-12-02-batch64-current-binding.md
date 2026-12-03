# Batch64 当前参数全图实验

沿用 batch39 已通过路径，扩展代表 Graph0（SHA256 `49dcfe56a4d2ff5b80007bf87219ce929a9bb19cfe884ff8f67b80f1c36feafd`，结构 `faf130becc3d30bcb15c43cba99ab2b1b72c8bce8170d76623542eb307fa3fef`）。当前实现未 GPU 验证。

假设：705 当前算子、129 norm、128 attention/merge、3 tail、129 pull 和3个当前 alibi 初始化 kernel，加1个事件，可生成1,098节点全图并保持模型输出。唯一主要变量为 shape64 模板和对应当前资源。新增3节点由固定 FlashInfer `get_alibi_slopes(16)` 当前局部调用生成，初始化结果发布到当前 cache 并由图持有；其余沿用batch39生产路径。无完整模型capture，不读取目标rank完整节点归档。

版本：SGLang b8eab207d843333be3a5a6739678dd59fe47e89a；Foundry ops f0f25954c50ad3588d2f765b80c815a50739df3734fedaa6dea0e95ebae2760f，FlashInfer0.7.4。隔离目录 `graph0-shape64-plan-20261202`；本次overlay及全部来源哈希存summary。

验收：四rank各1,098节点/1,097函数，输出 `[64,151936]` 先填NaN再replay，要求全部有限且对同rank eager allclose(atol=.05,rtol=.005)，完整decode capture计数0。受控输入token1/position0/seq_len1。启动420s超时、异常或输出不匹配即清理；无新信息连续两次同假设失败则调整。时间由服务器monotonic采集，启动含诊断准备，不作性能结论。17项相关CPU测试通过。

## 16:27 结果

`run-20261202-1625-full` 四rank通过：各1,098节点、1,097当前函数、3个当前alibi初始化节点；NaN输出被覆盖，`[64,151936]` logits与本rank eager逐元素相等、最大/平均绝对误差0，完整模型capture计数0。85.039s为诊断启动墙钟。claim `c_39af0a6ef48146c78b24cda555aba30c` 已释放，GPU进程清空。原始证据：`experiments/results/h20-2026-12-02-graph0-current-full/run-20261202-1625-full/`。

至此batch2/8/39/64分别在独立启动内通过四rank全图受控单次输出；尚未证明同进程多图同时持有/切换、全64图生产、正常服务或净收益。下一步一次采集全64图代表调用，并共享rank资源生成多图。
