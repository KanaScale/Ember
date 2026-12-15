"""Compile archive capabilities separately from process-local LOAD choices."""
from dataclasses import dataclass
import json
import os
from pathlib import Path


def enabled(name):
    return os.environ.get('EMBER_' + name) == '1'


def startup_overlap(config):
    """LOAD policy only. Never change the saved execution plan."""
    if config.mode != 'load' or (config.world_size == 2 and not config.overlap_weight_loading):
        return False
    default = (os.environ.get('EMBER_DP_STARTUP_OVERLAP', '1')
               if config.world_size == 1 else '1')
    return os.environ.get('EMBER_STARTUP_OVERLAP', default) == '1'


def tokenizer_class(model=None):
    # Resolve only the verified implementation. Each engine owns its tokenizer.
    if model:
        path = Path(model) / 'tokenizer_config.json'
        if path.is_file():
            config = json.loads(path.read_text())
            if config.get('tokenizer_class') == 'Qwen2Tokenizer' and 'auto_map' not in config:
                import transformers
                if transformers.__version__ == '5.19.0':
                    return transformers.Qwen2Tokenizer
    from transformers import AutoTokenizer
    return AutoTokenizer


def _ep_prefill_aot(config, model):
    if config.mode != 'save':
        return False
    if 'EMBER_EP_PREFILL_AOT' in os.environ:
        return enabled('EP_PREFILL_AOT')
    if not (model and model.get('model_type') == 'qwen3_moe' and model.get('head_dim') == 128
            and model.get('rope_scaling') is None and enabled('EP_EXECUTION_FUSION')
            and enabled('MOE_AOT') and config.ep_fused_moe and config.ep_attention_dp
            and config.world_size == 4 and config.attention == 'flashinfer'
            and not config.prefill_graphs and not config.fa3_fence):
        return False
    from importlib.metadata import version
    return version('flashinfer-python') == '0.7.4'


@dataclass(frozen=True)
class StartupArtifacts:
    prefill_init: bool
    prefill_aot: bool
    flashinfer_aot: bool
    moe_aot: bool
    weight_index: bool
    ep_prefill_aot: bool = False

    @classmethod
    def resolve(cls, config, *, model=None):
        prefill = (config.uses_init_plan and not config.decode_fusion
                   and config.prefill_graphs
                   and enabled('PREFILL_INIT_PLAN'))
        return cls(prefill, enabled('PREFILL_AOT'), enabled('FLASHINFER_AOT'),
                   enabled('MOE_AOT'), enabled('WEIGHT_INDEX'),
                   _ep_prefill_aot(config, model))

    def validate(self, c):
        if self.prefill_init and not (c.uses_init_plan and c.prefill_graphs and not c.decode_fusion):
            raise ValueError('prefill initialization requires paged prefill graphs')
        if self.prefill_aot and not (self.prefill_init and c.prefill_qkv_fusion):
            raise ValueError('prefill AOT requires prefill InitPlan and QKV fusion')
        if self.flashinfer_aot and (not self.prefill_aot or c.fa3_fence):
            raise ValueError('FlashInfer AOT requires prefill AOT without a private FA3 library')
        if self.moe_aot and not (c.uses_init_plan and c.ep_prefill and c.prefill_chunk_size
                                 and not enabled('EP_EAGER_PREFILL')):
            raise ValueError('MoE AOT requires fused expert prefill and InitPlan')
        if self.ep_prefill_aot and not (self.moe_aot and c.world_size == 4 and c.ep_attention_dp
                                        and c.attention == 'flashinfer' and not c.fa3_fence
                                        and not c.prefill_graphs):
            raise ValueError('EP prefill AOT requires four local-attention experts and MoE AOT')
        if self.weight_index and not (c.uses_init_plan and c.overlap_weight_loading
                                      and not enabled('PACKED_WEIGHTS')):
            raise ValueError('weight index requires checkpoint-backed overlapped InitPlan')


@dataclass(frozen=True)
class StartupPlan:
    artifacts: StartupArtifacts
    early_meta: bool
    transfer: bool
    on_storage: bool
    native_library: str | None
    preload_host: bool
    read_files: bool
    overlap_comm: bool
    early_backend: bool
    prime_prefill: bool

    def weight_restore(self, config, transfers, rank, replica_group, *, image=False):
        """LOAD-only ablation. No change to SAVE or the request execution plan."""
        mode = os.environ.get('EMBER_WEIGHT_RESTORE', 'root' if image else 'model')
        if mode not in ('model', 'host', 'layout', 'root'):
            raise ValueError('unknown EMBER_WEIGHT_RESTORE mode')
        if mode == 'model':
            return mode, 'original storage callback'
        if not (self.read_files and self.native_library and self.on_storage and config.weight_packing
                and transfers and transfers[rank] and replica_group is None
                and os.environ.get('EMBER_WEIGHT_TRANSFER_PLAN', '1') != '0'):
            return 'model', 'requires direct packed checkpoint plan without replica gather'
        return mode, 'packed indexed transfer'

    @classmethod
    def bind(cls, config, artifacts, *, early_cuda, image=False):
        artifacts.validate(config)
        load = config.mode == 'load'
        early_meta = load and not image and enabled('EARLY_MODEL_META')
        if early_meta and not early_cuda:
            raise ValueError('early model construction requires early CUDA initialization')
        transfer = (load and config.uses_init_plan and config.overlap_weight_loading
                    and enabled('WEIGHT_TRANSFER_OVERLAP'))
        on_storage = transfer and enabled('WEIGHT_ON_STORAGE')
        library = os.environ.get('EMBER_WEIGHT_TRANSFER_LIBRARY') if load else None
        if library and not (on_storage and config.dtype == 'bfloat16'
                            and (config.decode_fastpath or artifacts.weight_index)):
            raise ValueError('native transfer requires early BF16 loading with dense views or a SAVE index')
        preload_host = ((early_meta or image) and startup_overlap(config)
                        and (artifacts.flashinfer_aot or artifacts.moe_aot))
        caps = config.capabilities
        overlap_comm = (preload_host and config.decode_reduce_norm
                        and os.environ.get('EMBER_COMM_OVERLAP', '1') == '1')
        read_files = bool(preload_host and library and artifacts.weight_index)
        dense_ready = preload_host and artifacts.flashinfer_aot and caps.dense_prefill
        # Full local replicas need the storage callback as soon as possible.
        # Let their normal imports overlap H2D, independently of eager priming.
        prefer_transfer = on_storage and caps.reduction == 'local'
        early_backend = (dense_ready and (not config.decode_reduce_norm or overlap_comm)
                         and os.environ.get('EMBER_TP_EARLY_BACKEND', '0' if prefer_transfer else '1') == '1')
        prime_prefill = (dense_ready and transfer and artifacts.prefill_init
                         and os.environ.get('EMBER_TP_PRIME', '1') == '1')
        return cls(artifacts, early_meta, transfer, on_storage, library, preload_host,
                   read_files, overlap_comm, early_backend, prime_prefill)
