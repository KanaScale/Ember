# 已撤回的资源策略实验

2026-12-06用户指定回到`memory-budget-20261206/source-v3.tar.gz`对应版本。跨组依赖回收与小批decode混合执行的生产接入均已撤回；本目录保留相关测试和实验脚本，不属于当前测试入口。

原冻结源码和完整结果仍位于`experiments/results/prefix-reclaim-20261206/`、`experiments/results/mixed-decode-20261206/`，服务器同名runs目录保留。复现这些历史实验时使用对应冻结源码，而非当前生产模块。

退役测试以`.py.txt`保存，避免默认测试发现导入已撤回的生产API。
