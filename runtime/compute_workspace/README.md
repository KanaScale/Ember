# GEMM/attention 共享工作区绑定

`blas.cpp` 只在准备和关闭阶段运行：把当前worker stream的Torch/cuBLAS workspace缓存条目绑定到schema规划的32 MiB视图，底层复用原128 MiB attention存储。原Torch GEMM分派和计算kernel继续使用，初始化默认stream的32 MiB工作区保持原样。

离线构建（使用服务环境的Python/Torch与CUDA头文件）：

```bash
CUDA_VISIBLE_DEVICES='' python runtime/compute_workspace/build.py --output runtime/compute_workspace/build
```

默认从上述目录加载`ember_blas_workspace.so`。独立部署产物可通过`EMBER_BLAS_WORKSPACE_LIBRARY=/absolute/path/ember_blas_workspace.so`指定；LOAD仅加载，不触发编译。原Foundry v4库保持不变，新绑定库SHA256和Torch身份纳入execution contract。

入口为`--operator-resources --shared-blas-workspace`，使用新的SAVE归档。准备时绑定发生在worker stream首次cuBLAS工作区分配之前；图销毁/unpin后移除缓存条目，再释放schema工作区。Tensor owner保留底层存储，关闭时不直接释放别的owner的地址。

适用范围：当前针对固定Torch ABI、原32 MiB cuBLAS容量及合格128 MiB attention共槽布局；新构建或后端变更需要重新验证及SAVE，性能与模型资格以项目实验记录为准。
