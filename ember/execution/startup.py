"""Compile archive capabilities separately from process-local LOAD choices."""
from dataclasses import dataclass
import json
import os
from pathlib import Path


def enabled(name):
    return os.environ.get('EMBER_' + name) == '1'


def import_snapshot():
    """Inspect already loaded modules only, without triggering capability probes."""
    import sys
    watched = ('torch', 'triton', 'transformers', 'torchvision', 'peft', 'flashinfer', 'vllm',
               'flashinfer.fused_moe', 'flashinfer.gemm', 'ember.models.dense_tp',
               'ember.models.qwen3_moe', 'ember.models.expert_parallel',
               'ember.execution.moe_aot', 'ember.weights.expert_slices', 'ember.weights.lora', 'ember.weights.batched_lora',
               'ember.weights.graph_lora','ember.weights.lora_kernel',
               'ember.models.weight_only', 'ember.models.weight_only_kernel', 'ember.models.w8a8_kernel', 'ember.cache.layer_attention', 'ember.cache.window_plan', 'ember.cache.window_memory', 'ember.cache.window_schedule',
               'ember.cache.recurrent', 'ember.scheduling.recurrent', 'ember.models.gated_delta', 'ember.models.qwen3_5',
               'ember.execution.expert_trace','ember.execution.expert_traffic','ember.execution.expert_placement','ember.sampling.mtp',
               'ember.distributed.attention_groups','ember.execution.context_packet',
               'ember.distributed.hybrid_group','ember.weights.hybrid_slices','ember.execution.hybrid_chat',
               'ember.engine.releases','ember.cache.external_prefix','jinja2','ember.distributed.draft_group','ember.distributed.visual_group',
               'ember.models.mtp', 'ember.sampling.rejection', 'ember.models.int8_experts',
               'ember.models.int8_expert_kernel', 'ember.weights.adapter_versions', 'ember.serving.stream',
               'ember.models.dynamic_vision', 'ember.models.pooled_text', 'ember.execution.text_protocol', 'ember.execution.text_execution', 'ember.distributed.text_worker', 'ember.cache.latent', 'ember.cache.split_kv', 'ember.cache.transfer', 'ember.cache.transfer_worker', 'ember.cache.host_prefix', 'ember.engine.routing', 'ember.engine.disaggregated', 'ember.engine.replica_pool', 'ember.models.minicpm3', 'ember.models.mla_prepare', 'ember.execution.mla_startup', 'ember.execution.split_image', 'ember.graphs.serial_prefill', 'ember.multimodal.encoder',
               'ember.weights.quantize', 'ember.models.visual_tokens', 'PIL',
               'ember.sampling.sampler','ember.sampling.device','ember.execution.score_buffer','ember.execution.score_rows','ember.sampling.constraints',
               'ember.sampling.speculation','ember.sampling.draft_lookup','ember.serving','xgrammar','jsonschema')
    return dict(count=len(sys.modules), loaded=[k for k in watched if k in sys.modules])


def startup_overlap(config):
    """LOAD policy only. Never change the saved execution plan."""
    if config.mode != 'load' or (config.world_size == 2 and not config.overlap_weight_loading):
        return False
    default = (os.environ.get('EMBER_DP_STARTUP_OVERLAP', '1')
               if config.world_size == 1 else '1')
    return os.environ.get('EMBER_STARTUP_OVERLAP', default) == '1'


def can_bind_image(c,plan,env,replica=None):
    return bool(c.mode=='load' and plan.images and plan.startup.image_family and replica is None
                and env.get('EMBER_EXECUTION_IMAGE')!='0' and env.get('EMBER_WEIGHT_TRANSFER_LIBRARY')
                and env.get('EMBER_WEIGHT_RESTORE','root')=='root'
                and all(env.get('EMBER_'+k,'1')=='1' for k in
                        ('WEIGHT_TRANSFER_OVERLAP','WEIGHT_ON_STORAGE','WEIGHT_TRANSFER_PLAN',
                         'STARTUP_OVERLAP','EARLY_CUDA_INIT')) and startup_overlap(c))


def inherit_image_startup(c,plan,env,replica=None):
    if can_bind_image(c,plan,env,replica):
        for name in ('WEIGHT_TRANSFER_OVERLAP','WEIGHT_ON_STORAGE','NATIVE_LOAD'):
            env.setdefault('EMBER_'+name,'1')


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
    from ember.models.adapter import has_experts
    if not (model and has_experts(config,model.get('model_type')) and model.get('head_dim') == 128
            and model.get('rope_scaling') is None and enabled('EP_EXECUTION_FUSION')
            and enabled('MOE_AOT') and config.ep_fused_moe and config.ep_attention_dp
            and config.world_size == 4 and config.attention == 'flashinfer'
            and not config.prefill_graphs and not config.fa3_fence):
        return False
    from importlib.metadata import version
    return version('flashinfer-python') == '0.7.4'


def standalone_norm_eligible(c, model):
    """Only rank-local, contiguous BF16 hidden rows use the exported entry point."""
    if not (model and c.mode=='save' and c.uses_init_plan and c.optimized and c.prefill_chunk_size
            and c.overlap_weight_loading and not c.prefill_qkv_fusion and not c.decode_fusion
            and not c.ep_attention_dp and not model.get('quantization_config')
            and not model.get('ember_vision') and os.environ.get('EMBER_EXACT_CUTE_NORM','1')=='1'
            and os.environ.get('FLASHINFER_USE_CUDA_NORM')!='1'):
        return False
    from ember.models.adapter import startup_adapter
    adapter = startup_adapter(c,model['model_type'])
    return bool(adapter and adapter.standalone_hidden_norm and model['hidden_size']%8==0)


@dataclass(frozen=True)
class StartupArtifacts:
    prefill_init: bool
    prefill_aot: bool
    flashinfer_aot: bool
    moe_aot: bool
    weight_index: bool
    ep_prefill_aot: bool = False
    standalone_norm: bool = False
    image_family: str = ''
    serial_shapes: tuple = ()

    def __post_init__(self):
        if isinstance(self.serial_shapes,list):
            object.__setattr__(self,'serial_shapes',tuple(map(tuple,self.serial_shapes)))

    @classmethod
    def resolve(cls, config, *, model=None):
        prefill = (config.uses_init_plan and not config.decode_fusion
                   and config.prefill_graphs
                   and enabled('PREFILL_INIT_PLAN'))
        standalone = standalone_norm_eligible(config,model)
        family,shapes = '',()
        if standalone:
            from ember.models.adapter import startup_adapter
            adapter = startup_adapter(config,model['model_type'])
            if (adapter.serial_prefill and config.mla_fusion and config.decode_fastpath
                    and not config.prefill_graphs and not config.activation_arena
                    and not config.lora_graph and os.environ.get('EMBER_PREFILL_INIT_PLAN','1')!='0'):
                from .prefill_shapes import serial_shapes
                shapes = serial_shapes(config)
        if (standalone and config.weight_packing and config.decode_fastpath and config.mla_fusion
                and not config.lora_graph and not config.score_graph and not enabled('PACKED_WEIGHTS')
                and os.environ.get('EMBER_EXECUTION_IMAGE')!='0' and os.environ.get('EMBER_WEIGHT_INDEX')!='0'):
            family = adapter.image_family or ''
        flash = enabled('FLASHINFER_AOT') and getattr(config, 'operator_backend', 'ember') == 'ember'
        return cls(prefill or bool(shapes), enabled('PREFILL_AOT'), flash,
                   enabled('MOE_AOT'), enabled('WEIGHT_INDEX') or bool(family),
                   _ep_prefill_aot(config, model),standalone,family,shapes)

    def validate(self, c):
        if self.image_family and not (self.standalone_norm and self.weight_index and c.weight_packing
                and c.decode_fastpath and c.mla_fusion):
            raise ValueError('inconsistent portable image capabilities')
        if self.standalone_norm and not (c.uses_init_plan and c.prefill_chunk_size and not self.prefill_aot):
            raise ValueError('incompatible standalone norm plan')
        if self.serial_shapes and not (self.prefill_init and self.standalone_norm and c.mla_fusion
                and c.decode_fastpath and not c.prefill_graphs and not c.activation_arena and not c.lora_graph):
            raise ValueError('incompatible serial prefill graph plan')
        if self.prefill_init and not (c.uses_init_plan and (c.prefill_graphs or self.serial_shapes) and not c.decode_fusion):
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

    @staticmethod
    def overlap_tokenizer(independent_workers):
        # Tokenization is independent when rank inputs are checkpoint metadata only.
        return independent_workers and os.environ.get('EMBER_TOKENIZER_OVERLAP','1')=='1'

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
        dense_aot = artifacts.flashinfer_aot or (artifacts.prefill_aot and
                    getattr(config, 'operator_backend', 'ember') == 'vllm')
        preload_host = ((early_meta or image) and startup_overlap(config)
                        and (dense_aot or artifacts.moe_aot or artifacts.standalone_norm))
        caps = config.capabilities
        overlap_comm = (preload_host and config.decode_reduce_norm
                        and os.environ.get('EMBER_COMM_OVERLAP', '1') == '1')
        read_files = bool(preload_host and library and artifacts.weight_index)
        dense_ready = preload_host and dense_aot and caps.dense_prefill
        # Full local replicas need the storage callback as soon as possible.
        # Let their normal imports overlap H2D, independently of eager priming.
        prefer_transfer = on_storage and caps.reduction == 'local'
        early_backend = (preload_host and artifacts.standalone_norm) or (
                         dense_ready and (not config.decode_reduce_norm or overlap_comm)
                         and os.environ.get('EMBER_TP_EARLY_BACKEND', '0' if prefer_transfer else '1') == '1')
        prime_prefill = (dense_ready and transfer and artifacts.prefill_init
                         and os.environ.get('EMBER_TP_PRIME', '1') == '1')
        return cls(artifacts, early_meta, transfer, on_storage, library, preload_host,
                   read_files, overlap_comm, early_backend, prime_prefill)
