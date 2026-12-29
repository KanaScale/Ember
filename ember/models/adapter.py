"""Model structure and TP loading; graph lifetimes remain model-independent."""
from importlib import import_module


class DenseTPAdapter:
    # Adapters opt in by operator semantics, not by checkpoint name.
    operators = {}
    standalone_hidden_norm = False
    image_family = None
    serial_prefill = False

    def __init__(self, config, group_plan=None):
        self.options = config
        cls = getattr(import_module(self.config_module), self.config_name)
        spec = getattr(config, 'adapter_spec', None)
        if spec and type(self) in MODEL_ADAPTERS.values() and spec['model_type'] != cls.model_type:
            from ember.distributed.config import model_identity
            raw = model_identity(config.model)
            if raw['model_type'] != spec['model_type']:
                raise ValueError('registered checkpoint type changed')
            self.config = cls.from_dict(dict(raw, model_type=cls.model_type))
        else:
            self.config = cls.from_directory(config.model)
        if group_plan is None:
            from ember.execution.planning import GroupPlan
            from ember.distributed.config import model_identity
            raw = model_identity(config.model)
            group_plan = GroupPlan.resolve(config,raw['model_type'],model=raw)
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
        if getattr(c, 'operator_backend', 'ember') == 'vllm':
            if not deferred or not all(fusion_support(self.operators).values()):
                raise ValueError('vLLM operators require a deferred dense GQA layout with QK RMSNorm')
            kwargs['operator_config'] = c
        model = (allocate_dense_tp(self.config, collective, on_storage=on_storage, meta_model=meta_model,
                                   prefill_aot=self.plan.startup.prefill_aot, weight_layout=weight_layout,
                                   standalone_norm=self.plan.startup.standalone_norm,
                                   fixed_weights=bool(self.plan.startup.image_family),
                                   image_layout=image_layout, **kwargs) if deferred else
                 load_dense_tp(c.model, self.config, collective, **kwargs))
        if c.decode_fusion:
            for layer in model.model.layers:
                layer.self_attn.decode_fusion = True
        if c.prefill_qkv_fusion:
            ops = getattr(model, 'dense_ops', None)
            if ops is None:
                from .prefill_prepare import prepare_prefill
            else:
                prepare_prefill = ops.prepare
            if model.config.head_dim!=128 or model.config.rope_scaling is not None:
                raise ValueError('prefill_qkv_fusion requires head_dim 128 and unscaled RoPE')
            for layer in model.model.layers:
                layer.self_attn.prefill_qkv_prepare = prepare_prefill
            model.prefill_prepare_contract = {'version':1,'phase':'paged-prefill',
                'operations':['qk-rmsnorm','rope','kv-write'],'norm_boundary':'bfloat16',
                'kv_layout':'tensor-strides','query_owner':'graph-pool-or-eager',
                'head_dim':128,'rope_theta':model.config.rope_theta}
            if ops is not None:
                model.prefill_prepare_contract.update(ops.qkv_contract)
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
    operators = dict(layout='dense-gqa-v1', qk_norm='rms', residual='bfloat16')
    supports_decode_fusion = True


class MiniCPM3Adapter(DenseTPAdapter):
    standalone_hidden_norm = True
    image_family = 'split-mla-v1'
    serial_prefill = True
    config_module, config_name = 'ember.models.minicpm3', 'MiniCPM3Config'
    supports_decode_fusion = False

    def create_model(self,*args,**kwargs):
        model = super().create_model(*args,**kwargs)
        if self.options.mla_fusion:
            model.model.fuse_mla = True
        return model


class LlamaTPAdapter(DenseTPAdapter):
    operators = dict(layout='dense-gqa-v1')
    config_module, config_name = 'ember.models.llama', 'LlamaConfig'
    supports_decode_fusion = False


class Qwen3MoeEPAdapter(DenseTPAdapter):
    operators = dict(layout='routed-gqa-v1',ffn='expert')

    def __init__(self, config, group_plan=None):
        super().__init__(config,group_plan)
        if self.plan.expert_slots:
            from dataclasses import replace
            self.config = replace(self.config,expert_slots=self.plan.expert_slots)

    config_module, config_name = 'ember.models.qwen3_moe', 'Qwen3MoeConfig'
    supports_decode_fusion = False


MODEL_ADAPTERS = {'minicpm3': MiniCPM3Adapter, 'qwen3': Qwen3TPAdapter, 'llama': LlamaTPAdapter,
                  'qwen3_moe': Qwen3MoeEPAdapter}


# CPU-only task descriptors. Resolve classes only at the worker boundary.
TEXT_TASKS = {
    'hybrid': ('qwen3_5_text', 'hybrid', 'ember.models.qwen3_5:Qwen35Text', (1,2,4)),
    'embed': ('qwen3', 'pooled', 'ember.models.pooled_text:PooledText', (1,)),
    'rerank': ('qwen3', 'pooled', 'ember.models.pooled_text:PooledText', (1,)),
}


def _declaration(config, model_type):
    spec = getattr(config, 'adapter_spec', None)
    if config is None:
        from ember.distributed.config import MODEL_REGISTRY
        spec = MODEL_REGISTRY.get(model_type)
    return spec


def task_capability(model_type, task='generate', *, tp=1, config=None):
    """Static task/partition support. Tensor and runtime checks follow at binding."""
    reason = entry = family = None
    if task == 'generate':
        spec = _declaration(config,model_type)
        cls = MODEL_ADAPTERS.get(model_type)
        widths = (1,2,4)
        if spec and spec['model_type']==model_type:
            entry = spec['entry']
        elif cls:
            entry = cls.__module__+':'+cls.__name__
        else:
            reason = 'unregistered model type: '+str(model_type)
        if entry:
            family = 'expert' if has_experts(config,model_type) else 'decoder'
    elif task in TEXT_TASKS:
        expected,family,entry,widths = TEXT_TASKS[task]
        if model_type!=expected:
            reason = f'unsupported text task {task} for {model_type}'
    else:
        reason,widths = f'unknown task {task}',()
    if not reason and tp not in widths:
        reason = f'{task} supports TP widths {widths}, got {tp}'
    return dict(model_type=model_type,task=task,tp=tp,family=family,entry=entry,
                supported=reason is None,reason=reason)


def require_task(model_type, task, *, tp=1, config=None):
    choice = task_capability(model_type,task,tp=tp,config=config)
    if not choice['supported']:
        raise ValueError(choice['reason'])
    return choice


def has_experts(config, model_type):
    return dense_operators(config,model_type).get('ffn')=='expert'


def dense_gqa(config,model_type):
    return dense_operators(config,model_type).get('layout')=='dense-gqa-v1'


# Trusted deployment registrations. Checkpoints never supply Python import paths.
def startup_adapter(config, model_type):
    # Read local declarations only. Never import an extension on the coordinator.
    spec = getattr(config,'adapter_spec',None)
    return MODEL_ADAPTERS.get(spec.get('startup_like') if spec else model_type)


def register_model(model_type, entry, *, revision, startup_like=None, operators=None):
    """Register an installed decoder adapter before constructing ParallelConfig."""
    from ember.distributed.config import MODEL_REGISTRY
    module, _, cls = entry.partition(':')
    if (not model_type or model_type in MODEL_ADAPTERS or model_type in MODEL_REGISTRY or
            not all(s.isidentifier() for s in module.split('.')) or not cls.isidentifier()
            or not isinstance(revision,str) or not revision):
        raise ValueError('invalid or duplicate adapter registration')
    spec = dict(model_type=model_type, entry=entry, revision=revision)
    if startup_like is not None:
        if startup_like not in MODEL_ADAPTERS:
            raise ValueError('unknown startup adapter')
        spec['startup_like'] = startup_like
    builtin = next((a for a in MODEL_ADAPTERS.values()
                    if entry == a.__module__+':'+a.__name__), None)
    if operators is None and builtin:
        operators = builtin.operators
    if operators:
        spec['operators'] = dict(operators)
    if builtin and (builtin.operators.get('ffn')=='expert') != (spec.get('operators',{}).get('ffn')=='expert'):
        raise ValueError('expert declaration differs from worker implementation')
    MODEL_REGISTRY[model_type] = spec


def dense_operators(config, model_type):
    spec = _declaration(config,model_type)
    if spec:
        return spec.get('operators', {})
    return getattr(MODEL_ADAPTERS.get(model_type), 'operators', {})


def fusion_support(ops):
    dense = ops.get('layout') == 'dense-gqa-v1'
    qk = dense and ops.get('qk_norm') == 'rms'
    return dict(decode_reduce_norm=dense and ops.get('residual') == 'bfloat16',
                prefill_qkv_fusion=qk, decode_fusion=qk)


def load_adapter(spec):
    module, name = spec['entry'].split(':')
    cls = getattr(import_module(module),name)
    if not issubclass(cls,DenseTPAdapter):
        raise ValueError('registered adapters must implement DenseTPAdapter')
    return cls


def check_features(identity, config=None):
    # No tensor, quantizer or processor imports in the coordinator.
    import os
    q = identity.get('quantization_config')
    vision = identity.get('ember_vision')
    if not dense_gqa(config,identity['model_type']):
        raise ValueError('prepared features require a dense GQA decoder')
    if q and (q.get('quant_method') != 'ember-weight-only-v1' or
              q.get('format') not in ('int4', 'int8', 'fp8', 'awq', 'gptq') or
              type(q.get('group_size')) is not int or q['group_size'] <= 0):
        raise ValueError('unsupported checkpoint, run ember.weights.quantize first')
    if vision and (vision.get('format') != 'ember-clip-v1' or
                   type(vision.get('slots')) is not int or vision['slots'] <= 0):
        raise ValueError('invalid prepared vision model')
    if config is None:
        return
    if config.mixed_backbone or os.environ.get('EMBER_EXECUTION_IMAGE') == '1':
        raise ValueError('the BF16 execution image and fixed mixed backbone bypass prepared modules')
    if q:
        if os.environ.get('EMBER_PACKED_WEIGHTS') == '1':
            raise ValueError('single-dtype rank packs cannot store quantized weights')
        tp = config.attention_tp_size or config.world_size
        for key in ('hidden_size', 'intermediate_size'):
            if identity[key] % q['group_size']:
                raise ValueError('group does not divide projection input')
        width = identity.get('head_dim', identity['hidden_size'] // identity['num_attention_heads'])
        if any(n % (tp * q['group_size']) for n in (
                identity['intermediate_size'], width * identity['num_attention_heads'])):
            raise ValueError('quantization group crosses a row-parallel shard')


def validate_model_execution(config, identity):
    if getattr(config,'w8a8',False):
        q = identity.get('quantization_config') or {}
        if (q.get('format') not in ('fp8','int8') or q.get('group_size') not in (32,64,128)
                or config.dtype!='bfloat16'):
            raise ValueError('W8A8 needs prepared FP8 or INT8 weights with groups of 32, 64 or 128 and BF16 inputs')
    if identity.get('quantization_config') or identity.get('ember_vision'):
        check_features(identity, config)
    spec = getattr(config,'adapter_spec',None)
    if spec:
        if spec['model_type'] != identity['model_type'] or spec['model_type'] in MODEL_ADAPTERS:
            raise ValueError('adapter identity differs from model type')
        adapter = None  # Imported only by the worker that materializes this model.
    else:
        adapter = MODEL_ADAPTERS.get(identity['model_type'])
    task = require_task(identity['model_type'],'generate',config=config,
                        tp=getattr(config,'attention_tp_size',0) or config.world_size)
    startup = startup_adapter(config,identity['model_type'])
    latent = startup is not None and startup.image_family=='split-mla-v1'
    if getattr(config,'mla_fusion',False):
        if (not latent or identity['qk_rope_head_dim'] not in (32,64)
                or identity['kv_lora_rank'] not in (128,256,512)):
            raise ValueError('MLA fusion requires supported split MLA projections')
    if latent:
        if config.max_context>identity['max_position_embeddings']:
            raise ValueError('context exceeds split MLA rotary extent')
        if (config.operator_resources or config.activation_arena or config.kv_dtype=='fp8'
                or config.attention!='flashinfer' or config.dtype!='bfloat16' or not config.prefill_chunk_size):
            raise ValueError('Split MLA requires BF16 paged MLA and chunked prefill')
        if identity['kv_lora_rank']%128:
            raise ValueError('FlashInfer MLA requires a multiple of 128 for the latent width')
    if task['family']=='expert':
        if identity.get('ember_experts') and (config.ep_fused_moe or config.dtype!='bfloat16'):
            raise ValueError('INT8 experts use BF16 activations and a distinct non-interleaved layout')
        if config.ep_fused_moe and (config.dtype != 'bfloat16' or config.weight_packing):
            raise ValueError('EP fused MoE requires BF16 and unpacked model storage')
        if (config.attention_tp_size == 1 and config.world_size > 1 and config.decode_fastpath):
            raise ValueError('pure EP currently requires full replicated vocabulary execution')
        if config.ep_attention_dp and not 0 < config.attention_tp_size < config.world_size:
            raise ValueError('EP attention DP requires multiple attention groups')
        if config.activation_arena or config.operator_resources:
            raise ValueError('MoE activation arena and operator resources need expert-aware layouts')
        if config.uses_init_plan:
            import os
            if os.environ.get('EMBER_PACKED_WEIGHTS') == '1':
                raise ValueError('rank-packed weights do not support EP expert slices')
    elif config.attention_tp_size not in (0, config.world_size):
        raise ValueError('independent attention groups require a MoE model')
    elif config.ep_fused_moe:
        raise ValueError('EP fused MoE requires a MoE model')
    if config.decode_reduce_norm or config.prefill_qkv_fusion or config.decode_fusion:
        for name, ok in fusion_support(dense_operators(config, identity['model_type'])).items():
            if getattr(config, name) and not ok:
                need = 'BF16 residuals' if name == 'decode_reduce_norm' else 'Q/K normalization'
                raise ValueError(f'{name} requires dense GQA with {need}')
    return adapter


def text_task_adapter(model_type, task):
    """Select only after the worker knows the text backbone and its output contract."""
    module,name = require_task(model_type,task)['entry'].split(':')
    return getattr(import_module(module),name)


def model_adapter(config, model_identity, group_plan=None):
    cls = validate_model_execution(config, model_identity)
    if cls is None:
        cls = load_adapter(config.adapter_spec)
    if has_experts(config,model_identity['model_type']) != (cls.operators.get('ffn')=='expert'):
        raise ValueError('expert declaration differs from worker implementation')
    adapter = cls(config, group_plan)
    spec = getattr(config,'adapter_spec',None)
    if spec and (declared := spec.get('operators')):
        if declared != cls.operators:
            raise ValueError('registered operators differ from worker implementation')
        c = adapter.config
        if ((declared.get('qk_norm') == 'rms' and not c.qk_norm)
                or (declared.get('residual') == 'bfloat16' and c.residual_in_fp32)):
            raise ValueError('registered operators differ from decoder configuration')
    return adapter
