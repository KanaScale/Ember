# 同源 norm 执行／描述出口

**状态：CUDA后端切换候选未通过原CuTe token参考，不推荐启用。** 随后的CuTe候选在`experiments/current_cute_norm_descriptors.py`，使用`EMBER_CUTE_NORM_DESCRIPTOR=1`及既有batch binding，不传下面两个CUDA模块参数，也不设置`FLASHINFER_USE_CUDA_NORM=1`。CuTe候选已通过全模型输出验收，三组启动中位数47.024秒、原重建46.782秒，未取得额外启动收益；保留opt-in，当前实验暂停。以下构建说明保留用于复现实验CUDA候选。

实验用FlashInfer CUDA norm后端，在原`RMSNorm`及`FusedAddRMSNorm`的launch处分出描述出口。正常执行仍走原kernel；描述路径不执行kernel、不capture。返回CUDA library kernel句柄、实际launch配置、ABI参数字节及资源槽角色。两条路径由同一JIT模块导出。

构建脚本固定已合格FlashInfer 0.7.4 header/source SHA；不修改安装目录，复制源文件保留原许可证。取得有效GPU分配后，在固定服务器环境执行：

```bash
CUDA_VISIBLE_DEVICES=4 MAX_JOBS=2 \
  /home/kanascale/ember-baselines/envs/sglang-foundry-push-probe/bin/python \
  experiments/overlays/explicit-norm/build.py --output /absolute/new/backend-directory
```

`build.json`记录编译时间、输入/生成源码SHA及模块路径。编译缓存和模型启动成本应分开记录。模块需要运行时Foundry hook记录当前library镜像；仅有磁盘so或旧函数地址不是有效当前函数注册。

性能入口`run_all64_sharedpath_performance.py`：

- 传`--norm-descriptor-module <build.json中的module_path>`，选择该模块和`FLASHINFER_USE_CUDA_NORM=1`，保留局部capture取参，作为同后端对照。
- 再加`--explicit-norm --batch-binding`，用当前Framework资源和后端描述直接生产norm参数。
- 两个参数都不传，保留原CuTe norm路径，用于评估净影响。

其余参数、Framework hook、当前来源配方和Foundry版本沿用已合格all64实验，不可省略。最终分支还引入了显式owner的当前launch契约，允许norm后端launch配置不同于旧CuTe模板；模板DAG及节点属性继续保留。这需要全模型验收，不是任意kernel替换的安全承诺。

本轮只直接支持RMSNorm/fused-add-RMSNorm，dtype为FP16/BF16，资源槽为input、output/residual、weight。运行模块及资源owner必须随最终图存活。原始证据和最终结论见[实验报告](../../../docs/experiments/2026-12-03-explicit-norm-descriptors.md)。
