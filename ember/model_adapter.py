"""Model structure and TP loading; graph lifetimes remain model-independent."""
from importlib import import_module


class DenseTPAdapter:
    def __init__(self, config):
        self.options = config
        cls = getattr(import_module(self.config_module), self.config_name)
        self.config = cls.from_directory(config.model)

    def create_model(self, collective, dtype, *, deferred):
        from .models.dense_tp import allocate_dense_tp, load_dense_tp
        c = self.options
        kwargs = dict(dtype=dtype, optimized=c.optimized, decode_fastpath=c.decode_fastpath, weight_packing=c.weight_packing)
        model = (allocate_dense_tp(self.config, collective, **kwargs) if deferred else
                 load_dense_tp(c.model, self.config, collective, **kwargs))
        if c.decode_fusion:
            for layer in model.model.layers:
                layer.self_attn.decode_fusion = True
        if c.prefill_qkv_fusion:
            from .models.prefill_prepare import prepare_prefill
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

    def weight_shards(self, model, collective):
        from .models.dense_tp import checkpoint_shards
        c = self.options
        return checkpoint_shards(c.model, model, collective,
                                 optimized=c.optimized, decode_fastpath=c.decode_fastpath)


class Qwen3TPAdapter(DenseTPAdapter):
    config_module, config_name = 'ember.models.qwen3', 'Qwen3Config'
    supports_decode_fusion = True


class LlamaTPAdapter(DenseTPAdapter):
    config_module, config_name = 'ember.models.llama', 'LlamaConfig'
    supports_decode_fusion = False


MODEL_ADAPTERS = {'qwen3': Qwen3TPAdapter, 'llama': LlamaTPAdapter}


def validate_model_execution(config, identity):
    adapter = MODEL_ADAPTERS[identity['model_type']]
    if config.decode_reduce_norm and identity['model_type'] != 'qwen3':
        raise ValueError('decode_reduce_norm currently requires Qwen3 BF16 residuals')
    if config.prefill_qkv_fusion and identity['model_type']!='qwen3':
        raise ValueError('prefill_qkv_fusion currently requires Qwen3 Q/K normalization')
    if config.decode_fusion and not adapter.supports_decode_fusion:
        raise ValueError('decode_fusion currently requires Qwen3 Q/K normalization; '
                         'use the paged attention path for Llama')
    return adapter


def model_adapter(config, model_identity):
    return validate_model_execution(config, model_identity)(config)
