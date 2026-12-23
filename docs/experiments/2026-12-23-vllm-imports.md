# vLLM 延迟导入后还会加载哪些依赖

2026-12-23 · [优化机制对照](../strategy/2026-12-23-optimization-precedents.md) · [SGLang 与 Ember 导入实验](2026-12-18-import-attribution.md)

**vLLM 0.35.0 已经按需解析公开 API 和模型类。** 在项目的 h20 基线环境中，仅解析 `LLM` 就会通过公共模块载入视觉、音频、视频和 MoE 相关代码，发生在选择模型之前。

| 同一新进程中的操作 | 已载入的 vllm 子模块数 | 观察到的模块 |
|---|---:|---|
| `import vllm` | 13 | 已加载 torch |
| `from vllm import LLM` | 533 | 已加载 torchvision、torchaudio、cv2、fused_moe 和模型注册表，尚未加载 Qwen3 模型实现 |

## 实际加载链

按首次进入 CPython 模块加载函数的调用栈简写，省略中间层。用 `sys.modules` 确认结果。

| 入口 | 公共路径 | 载入的模块 |
|---|---|---|
| 模型配置 | [transformers_utils.config](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/transformers_utils/config.py) → Transformers 的 image_processing_auto → 图像与音频工具 | torchvision、torchaudio |
| 采样参数 | [sampling_params](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/sampling_params.py) → [serial_utils](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/serial_utils.py) → multimodal → hasher → media.connector → [video](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/multimodal/video.py) | cv2 |
| 引擎核心 | fault_tolerance → [scheduler](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py) → [aux_output_connector](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/aux_output_connector/connector.py) → routed_experts_capturer 所在的包 | vllm.model_executor.layers.fused_moe |

[包入口](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/__init__.py)的 `__getattr__` 推迟公开对象解析，[模型注册表](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/registry.py)的 `_LazyRegisteredModel` 推迟模型类导入。两者都允许公共模块在自身被导入时继续加载顶层依赖。因此要检验某项功能是否真的延后，应从实际引擎入口追到它的所有导入路径。

## 复核

h20 的 `/data/nvme2/kanascale/envs/vllm-upstream-0.35.0/bin/python`，Python 3.12，设置 `CUDA_VISIBLE_DEVICES=''`、`HF_HUB_OFFLINE=1`、`VLLM_NO_USAGE_STATS=1`、`OMP_NUM_THREADS=1`，使用 `-B`。首轮发现 `find_spec` 也会记录包存在性查询，复核改用以下加载探针。

```python
import sys,importlib._bootstrap as bootstrap
watched=set("torch torchvision torchaudio cv2 vllm.multimodal vllm.model_executor.layers.fused_moe vllm.model_executor.models.registry vllm.model_executor.models.qwen3".split())
original=bootstrap._load_unlocked
def trace(spec):
    if spec.name in watched:
        frame=sys._getframe(1)
        stack=[]
        while frame:
            mod=frame.f_globals.get("__name__","")
            if not mod.startswith(("importlib","_frozen_importlib","__main__")) and (not stack or mod!=stack[-1].split(":")[0]):
                stack.append(mod+":"+str(frame.f_lineno))
            frame=frame.f_back
        print(spec.name,"<-"," <- ".join(stack[:24]))
    return original(spec)
bootstrap._load_unlocked=trace
def snap():
    print("all", len(sys.modules), "vllm",sum(m.startswith("vllm.") for m in sys.modules),"loaded", sorted(watched.intersection(sys.modules)))
import vllm
snap()
from vllm import LLM
snap()
print("CUDA",sys.modules["torch"].cuda.is_initialized())
```

**范围。** 仅覆盖这个安装环境的离线 LLM 类导入。未构造模型，探针结束时 PyTorch CUDA 未初始化。计数包含 `vllm.` 前缀的已载入模块，与 SGLang 实验中的导入查找名称计数不同。加载模块不代表执行了相应算子，不能据此推算 Ready 时间或移除依赖后的收益。
