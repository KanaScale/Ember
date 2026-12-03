# graph 63 静态准备 smoke 暂停记录

- 用户于 2026-11-30 北京时间约 16:08 指示：完成手头工作后暂停，待其检查。
- 唯一实验负责人（主 Agent）未启动模型/GPU 作业；已冻结的隔离 fork、manifest、归档清单、驱动与一次性 launcher 保留供后续重新核验。不能把 CPU 预检或静态 marker 当作模型结果。
- 取消前 `scheduler status --gpus 4 5 6 7` 的 `now=2026-11-30T08:08:32+00:00`，我方 reservation `r_1b3b9050409f498a878fc0222bb0797f` 原窗口 `09:00–11:00 UTC` 尚未开始；监控为 fresh，4–7 号当时的进程属于另一用户当前预约，非本任务。
- 随后 `scheduler reserve cancel r_1b3b9050409f498a878fc0222bb0797f` 返回 `state=cancelled`、`active_gpu_ids=[]`、`changed=4`，原计划窗口不再有效。本任务没有 claim、GPU worker 或需要清理的服务器进程。
- 恢复时重新使用 `gpu-scheduler` 查询并取得新预约，现场重核源码/补丁/脚本 SHA、隔离目录与进程占用；原 one-use launcher 只有在新预约 ID、窗口和版本门禁更新并复审后才能使用。不可沿用已取消 ID 启动。
