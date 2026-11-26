# 单卡正确性实验

`gpu_smoke.py` 在五个独立进程中运行 Hugging Face 参考、Ember eager、原生 CUDA Graph、Foundry SAVE、Foundry LOAD。每阶段保留 stdout、stderr、耗时和 token ID；最终结果写入 `summary.json`。LOAD 只在 SAVE 写出完整 archive 后运行。

需要先按实验室的 GPU scheduler 规范预约。`run_reserved_smoke.sh` 在启动时校验当前时间与本账号预约；校验成功后设置分配的物理 GPU ID，实验结束或失败时取消预约。它适合由用户级 systemd timer 在预约窗口内调用，所需环境变量为 `EMBER_RESERVATION_ID`、`EMBER_GPU_ID`、`EMBER_RESERVATION_START`、`EMBER_RESERVATION_END`、`EMBER_MODEL_DIR`、`EMBER_OUTPUT_DIR`、`EMBER_PYTHON`。若临时为这个定时作业启用了 user linger，可设置 `EMBER_RESTORE_LINGER=1`，脚本退出时会恢复为关闭状态。

直接运行（已持有 GPU 分配时）：

```bash
CUDA_VISIBLE_DEVICES=<allocated-physical-id> \
LD_LIBRARY_PATH="$HOME/envs/foundry-native-deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m experiments.gpu_smoke \
  --model /path/to/Qwen3-1.7B --output experiments/runs/manual-001
```

`all_passed=true` 要求五阶段成功，且 Ember 的每条路径都与 Hugging Face 的贪心生成 token ID 相同。这个实验验证功能，不代表性能比较；当前 PyTorch attention 和逐 token prefill 都还未针对吞吐优化。
