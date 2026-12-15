"""Model structure and TP loading; graph lifetimes remain model-independent."""
from importlib import import_module


class DenseTPAdapter:
    def __init__(self, config, group_plan=None):
        self.options = config
        cls = getattr(import_module(self.config_module), self.config_name)
        self.config = cls.from_directory(config.model)
        if group_plan is None:
            from ember.execution.planning import GroupPlan
            group_plan = GroupPlan.resolve(config, self.config.model_type)
        self.plan = group_plan

    def _structure(self):
        layout = self.plan.layout
        return dict(optimized=self.options.optimized, decode_fastpath=self.plan.communication.fastpath,
                    ep_fused_moe=self.options.ep_fused_moe, ep_attention_dp=bool(layout.private_rows),
                    expert_options=self.plan.experts, attention_tp_size=layout.attention_tp)

    def create_meta_model(self, collective, dtype):
        import torch
        from .dense_tp import build_tp_model
        with torch.device('meta'):
            return build_tp_model(self.config, collective,
                fused_kernels=self.options.optimized and dtype == torch.bfloat16,
                **self._structure())

    def create_model(self, collective, dtype, *, deferred, on_storage=None, meta_model=None,
                     weight_layout=None, image_layout=False):
        from .dense_tp import allocate_dense_tp, load_dense_tp
        c = self.options
        if c.ep_fused_moe:
            import torch
            if torch.cuda.get_device_capability() != (9, 0):
                raise ValueError('EP fused MoE requires SM90')
        kwargs = dict(dtype=dtype, weight_packing=c.weight_packing, **self._structure())
        model = (allocate_dense_tp(self.config, collective, on_storage=on_storage, meta_model=meta_model,
                                   prefill_aot=self.plan.startup.prefill_aot, weight_layout=weight_layout,
                                   image_layout=image_layout, **kwargs) if deferred else
                 load_dense_tp(c.model, self.config, collective, **kwargs))
        if c.decode_fusion:
            for layer in model.model.layers:
                layer.self_attn.decode_fusion = True
        if c.prefill_qkv_fusion:
            from .prefill_prepare import prepare_prefill
            if model.config.head_dim!=128 or model.config.rope_scaling is not None:
                raise ValueError('prefill_qkv_fusion requires head_dim 128 and unscaled RoPE')
            for layer in model.model.layers:
                layer.self_attn.prefill_qkv_prepare = prepare_prefill
            model.prefill_prepare_contract = {'version':1,'phase':'paged-prefill',
                'operations':['qk-rmsnorm','rope','kv-write'],'norm_boundary':'bfloat16',
                'kv_layout':'tensor-strides','query_owner':'graph-pool-or-eager',
                'head_dim':128,'rope_theta':model.config.rope_theta}
        if c.prefill_kv_only:
            model.prefill_kv_only = True
            model.prefill_prepare_contract['non_sampling_exit'] = 'last-layer-kv-write'
        return model

    def weight_shards(self, model, collective, weight_index=None):
        from .dense_tp import checkpoint_shards
        c = self.options
        return checkpoint_shards(c.model, model, collective, weight_index=weight_index,
                                 optimized=c.optimized, decode_fastpath=self.plan.communication.fastpath,
                                 attention_tp_size=self.plan.layout.attention_tp)


class Qwen3TPAdapter(DenseTPAdapter):
    config_module, config_name = 'ember.models.qwen3', 'Qwen3Config'
    supports_decode_fusion = True


class LlamaTPAdapter(DenseTPAdapter):
    config_module, config_name = 'ember.models.llama', 'LlamaConfig'
    supports_decode_fusion = False


class Qwen3MoeEPAdapter(DenseTPAdapter):
    config_module, config_name = 'ember.models.qwen3_moe', 'Qwen3MoeConfig'
    supports_decode_fusion = False


MODEL_ADAPTERS = {'qwen3': Qwen3TPAdapter, 'llama': LlamaTPAdapter,
                  'qwen3_moe': Qwen3MoeEPAdapter}


def validate_model_execution(config, identity):
    adapter = MODEL_ADAPTERS[identity['model_type']]
    if identity['model_type'] == 'qwen3_moe':
        if config.ep_fused_moe and (config.dtype != 'bfloat16' or config.weight_packing):
            raise ValueError('EP fused MoE requires BF16 and unpacked model storage')
        if (config.attention_tp_size == 1 and config.world_size > 1 and config.decode_fastpath):
            raise ValueError('pure EP currently requires full replicated vocabulary execution')
        if config.ep_attention_dp and config.attention_tp_size != 1:
            raise ValueError('EP attention DP requires a pure EP model')
        if config.activation_arena or config.operator_resources:
            raise ValueError('MoE activation arena and operator resources need expert-aware layouts')
        if config.uses_init_plan:
            import os
            if os.environ.get('EMBER_PACKED_WEIGHTS') == '1':
                raise ValueError('rank-packed weights do not support EP expert slices')
    elif config.attention_tp_size not in (0, config.world_size):
        raise ValueError('attention TP1 with multiple workers requires a MoE model')
    elif config.ep_fused_moe:
        raise ValueError('EP fused MoE requires a Qwen3 MoE model')
    if config.decode_reduce_norm and identity['model_type'] != 'qwen3':
        raise ValueError('decode_reduce_norm currently requires Qwen3 BF16 residuals')
    if config.prefill_qkv_fusion and identity['model_type']!='qwen3':
        raise ValueError('prefill_qkv_fusion currently requires Qwen3 Q/K normalization')
    if config.decode_fusion and not adapter.supports_decode_fusion:
        raise ValueError('decode_fusion currently requires Qwen3 Q/K normalization; '
                         'use the paged attention path for Llama')
    return adapter


def model_adapter(config, model_identity, group_plan=None):
    return validate_model_execution(config, model_identity)(config, group_plan)
