"""A rank-local, data-only executable for the packed dense TP path.

The image links the existing Foundry, AOT, transfer and resource archives. Its
instruction set is deliberately small: a fused residual decoder block repeated
in SAVE order, with explicit operand and scratch references. No Python object,
CUDA handle, request state or live KV content crosses the process boundary.
"""
from dataclasses import asdict
from hashlib import sha256
import json
from types import SimpleNamespace

from ember.resources.resource_plan import ResourcePlan

FORMAT = 'ember-dense-tp-v1'
FILE = 'execution-image.json'


def require_supported(c, plan, model_type):
    a = plan.startup
    if getattr(a,'image_family',''):
        from ember.models.adapter import startup_adapter
        adapter = startup_adapter(c,model_type)
        if (not adapter or a.image_family!=adapter.image_family or not c.mla_fusion
                or not a.weight_index or not c.weight_packing or not c.decode_fastpath):
            raise ValueError('adapter does not support this image family')
        return
    from ember.models.adapter import dense_operators, fusion_support
    if not (all(fusion_support(dense_operators(c,model_type)).values()) and c.dtype == 'bfloat16' and c.optimized and c.weight_packing
            and c.decode_fastpath and not c.decode_fusion and c.attention == 'flashinfer'
            and c.operator_resources and c.prefill_qkv_fusion and c.prefill_decode_overlap
            and not c.mixed_backbone and not c.ep_attention_dp and plan.layout.attention_tp > 1
            and a.prefill_init and a.prefill_aot and a.weight_index
            and (a.flashinfer_aot or getattr(c, 'operator_backend', 'ember') == 'vllm')):
        raise ValueError('execution image requires packed Qwen3 TP, paged fused QKV, overlap, AOT and indexed weights')


def compile_image(path, model, arena, plan, index, rank, *, startup=None):
    """Lower the actual SAVE operands, including aliases, without a naming convention."""
    family = getattr(getattr(plan,'startup',None),'image_family','')
    if family:
        from .split_image import FAMILY,lower
        if family!=FAMILY:
            raise ValueError('unknown execution image family')
        return _publish(path,model,plan,index,rank,family,lower(model),startup)
    if hasattr(model, 'dense_ops'):
        prepare_prefill = model.dense_ops.prepare
    else:
        from ember.models.prefill_prepare import prepare_prefill
    from ember.models.tp_fastpath import VocabParallelModel
    c = model.config
    if (not isinstance(model, VocabParallelModel) or not c.qk_norm or c.attention_bias
            or c.rope_scaling or c.residual_in_fp32 or list(model.buffers())
            or not model.model.fused or not index.get('transfer')):
        raise ValueError('unsupported dense image operands')
    weights = {id(v): name for name, v in model.named_parameters(remove_duplicate=False)}
    scratch = {id(v): name for name, v in arena.tensors.items()}

    def operand(op):
        return weights[id(op.weight)]

    blocks = []
    for layer in model.model.layers:
        a, m = layer.self_attn, layer.mlp
        if not (a.prefill_qkv_prepare == prepare_prefill and a.decode_qkv_prepare == prepare_prefill
                and m.fused and a.o_proj.direct_reduce and m.down_proj.direct_reduce):
            raise ValueError('unsupported dense image kernel')
        blocks.append(dict(
            weights=list(map(operand, (layer.input_layernorm, a.qkv_proj, a.q_norm, a.k_norm,
                                       a.o_proj, layer.post_attention_layernorm, m.gate_up_proj, m.down_proj))),
            outputs=[scratch[id(op.output_buffer)] for op in (a.qkv_proj, a, m.gate_up_proj, m)]))
    operands = dict(embedding=operand(model.model.embed_tokens), start=model.model.embed_tokens.start,
                   input_buffer=scratch[id(model.model.layers[0].input_layernorm.output_buffer)],
                   blocks=blocks, final_norm=operand(model.model.norm), head=operand(model.lm_head),
                   kv_only=getattr(model, 'prefill_kv_only', False))
    return _publish(path,model,plan,index,rank,FORMAT,operands,startup)


def _publish(path,model,plan,index,rank,family,operands,startup):
    program = dict(format=family,rank=rank,width=plan.layout.width,
                   communication=asdict(plan.communication),model=asdict(model.config),
                   manifest=sha256((path/'ember.json').read_bytes()).hexdigest(),
                   index=index['sha256'],transfer=index['transfer']['sha256'],**operands)
    if startup is not None:
        program['startup'] = startup
    data = json.dumps(program, separators=(',', ':')).encode()
    (path/FILE).write_bytes(data)
    return dict(format=family, sha256=sha256(data).hexdigest(), bytes=len(data), blocks=len(program['blocks']))


class ExecutionImage:
    def __init__(self, snapshot, plan, rank):
        data = (snapshot.path/FILE).read_bytes()
        if sha256(data).hexdigest() != plan.images[rank]:
            raise ValueError('execution image checksum mismatch')
        p = json.loads(data)
        family = getattr(getattr(plan,'startup',None),'image_family','') or FORMAT
        if (p['format'] != family or p['rank'] != rank or p['width'] != plan.layout.width
                or p['communication'] != asdict(plan.communication) or p['index'] != plan.weight_indices[rank]
                or p['transfer'] != plan.weight_transfers[rank] or len(p['blocks']) != p['model']['num_hidden_layers']):
            raise ValueError('execution image differs from the group plan')
        snapshot.verify(digest=p['manifest'])
        record = snapshot.record
        self.program = p
        self.config = SimpleNamespace(**p['model'])
        self.contracts = record['execution_resources']['contracts']
        if family==FORMAT:
            self.arena = self.contracts['activation_arena']
            if (self.arena['version'] != 2 or self.arena['max_tokens'] != plan.communication.rows
                    or not self.contracts['decode_attention']['use_tensor_cores']):
                raise ValueError('incompatible image arena or attention')
            self.activation_plan = ResourcePlan.from_image(self.arena['plan'])
        elif family!='split-mla-v1' or 'latent_kv' not in self.contracts:
            raise ValueError('incompatible split attention resources')
        self.workspace = ResourcePlan.from_image(record['resource_plan'])
        from ember.cache.capacity_plan import KVCapacityPlan
        capacity = record['compatibility']['kv_capacity'].copy()
        if capacity.pop('version') not in (1, 2):
            raise ValueError('unsupported KV capacity image')
        self.kv_capacity = KVCapacityPlan(**capacity)
