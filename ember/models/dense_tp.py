"""Dense model tensor parallelism with explicit row-reduction ownership.

Attention Q/K/V and MLP gate/up are column sharded; output/down are row
sharded. The experimental decode fast path also shards the vocabulary.
No SGLang engine, model runner or global parallel state.
"""
from dataclasses import replace
import os
from pathlib import Path
import re
import time

import torch
from torch import nn
from torch.nn import functional as F

from .dense import Attention, RMSNorm, DenseForCausalLM
from .rope import rope_frequencies


EXPERT_KEY = re.compile(r'(model\.layers\.\d+\.mlp)\.experts\.(\d+)\.(gate|up|down)_proj\.weight')


def local_config(config, world_size):
    for name in ("num_attention_heads", "num_key_value_heads", "intermediate_size"):
        if getattr(config, name) % world_size:
            raise ValueError(f"{name} must be divisible by TP size (KV replication not supported)")
    return replace(config, num_attention_heads=config.num_attention_heads // world_size,
                   num_key_value_heads=config.num_key_value_heads // world_size,
                   intermediate_size=config.intermediate_size // world_size)


def shard_axis(name):
    if any(f".{kind}." in name for kind in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")):
        return 0
    if name.endswith(("o_proj.weight", "down_proj.weight")):
        return 1
    return None


def shard_bounds(name, shape, rank, world_size):
    if not 0 <= rank < world_size:
        raise ValueError("invalid rank")
    axis = shard_axis(name)
    if axis is None:
        return tuple(slice(None) for _ in shape)
    if shape[axis] % world_size:
        raise ValueError(f"non-divisible checkpoint tensor: {name}")
    width = shape[axis] // world_size
    indices = [slice(None)] * len(shape)
    indices[axis] = slice(rank * width, (rank + 1) * width)
    return tuple(indices)


class RowParallelLinear(nn.Linear):
    def forward(self, value):
        if self.direct_reduce:
            return self.collective.linear_reduce(value, self.weight)
        return self.collective.all_reduce(F.linear(value, self.weight, self.bias))


class PackedAttention(Attention):
    def __init__(self, config, fused):
        super().__init__(config)
        self.fused = fused
        self.decode_fusion = False
        self.prefill_qkv_prepare = None
        self.decode_qkv_prepare = None
        self.rope_theta = config.rope_theta
        self.scaled_rope = config.rope_scaling is not None
        self.widths = (config.num_attention_heads * config.head_dim,
                       config.num_key_value_heads * config.head_dim,
                       config.num_key_value_heads * config.head_dim)
        del self.q_proj, self.k_proj, self.v_proj
        self.qkv_proj = nn.Linear(config.hidden_size, sum(self.widths), bias=config.attention_bias)

    def _qkv(self, x):
        return self.qkv_proj(x).split(self.widths, dim=-1)

    def forward(self, x, layer, positions, write_slots, context_slots,
                context_lengths, cache, decode_attention=None):
        if self.decode_fusion:
            from .decode_kernels import short_decode
            output = short_decode(self.qkv_proj(x), self.q_norm.weight, self.k_norm.weight,
                self.inv_freq, positions, write_slots, context_slots, context_lengths,
                cache.key[layer], cache.value[layer], self.num_heads, self.num_kv_heads,
                self.head_dim, self.q_norm.eps)
            return self.o_proj(output)
        if self.decode_qkv_prepare is not None and decode_attention is not None:
            q = self.decode_qkv_prepare(self.qkv_proj(x), self.q_norm.weight, self.k_norm.weight,
                positions, write_slots, cache.key[layer], cache.value[layer], self.num_heads,
                self.num_kv_heads, self.head_dim, self.q_norm.eps, self.rope_theta)
            output = self._paged_attention(decode_attention, q, cache.paged(layer))
            return self.o_proj(output.reshape(x.shape[0], -1))
        return super().forward(x, layer, positions, write_slots, context_slots,
                               context_lengths, cache, decode_attention)

    def _rope(self, q, k, positions):
        if self.fused and not self.scaled_rope:
            from flashinfer.rope import apply_rope_pos_ids
            return apply_rope_pos_ids(q, k, positions, interleave=False, rope_theta=self.rope_theta)
        return super()._rope(q, k, positions)

    def prefill_chunk(self, x, layer, positions, slots, past_slots, cache, prefill_attention=None):
        if self.prefill_qkv_prepare is None or prefill_attention is None:
            return super().prefill_chunk(x,layer,positions,slots,past_slots,cache,prefill_attention)
        prepare = getattr(prefill_attention,'padded_qkv',self.prefill_qkv_prepare)
        q = prepare(self.qkv_proj(x),self.q_norm.weight,self.k_norm.weight,
            positions,slots,cache.key[layer],cache.value[layer],self.num_heads,self.num_kv_heads,
            self.head_dim,self.q_norm.eps,self.rope_theta)
        output = self._paged_attention(prefill_attention,q,cache.paged(layer))
        return self.o_proj(output.reshape(x.shape[0],-1))

    def prefill_kv(self, x, layer, positions, slots, past_slots, cache, prefill_attention):
        # The final layer has no consumers after KV writes when no row samples.
        # Keep the packed GEMM shape so K/V retain the established arithmetic.
        self.prefill_qkv_prepare(self.qkv_proj(x),self.q_norm.weight,self.k_norm.weight,
            positions,slots,cache.key[layer],cache.value[layer],self.num_heads,self.num_kv_heads,
            self.head_dim,self.q_norm.eps,self.rope_theta,kv_only=True)


class PackedMLP(nn.Module):
    def __init__(self, config, fused):
        super().__init__()
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.fused = fused

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        if self.fused:
            from flashinfer.activation import silu_and_mul
            activated = silu_and_mul(gate_up)
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            activated = F.silu(gate) * up
        return self.down_proj(activated)


class FusedRMSNorm(RMSNorm):
    def forward(self, x):
        return self.prepared.rmsnorm(x.reshape(-1, x.shape[-1]), self.weight, self.eps).reshape(x.shape)


def packed_parameter(name, config):
    """Map one HF tensor directly into its rank-local packed parameter slice."""
    q = config.num_attention_heads * config.head_dim
    kv = config.num_key_value_heads * config.head_dim
    width = config.intermediate_size
    for source, target, offset, size in (
        ('q_proj', 'qkv_proj', 0, q), ('k_proj', 'qkv_proj', q, kv),
        ('v_proj', 'qkv_proj', q + kv, kv), ('gate_proj', 'gate_up_proj', 0, width),
        ('up_proj', 'gate_up_proj', width, width),
    ):
        if f'.{source}.' in name:
            return name.replace(f'.{source}.', f'.{target}.'), slice(offset, offset + size)
    return name, slice(None)


def build_tp_model(config, collective, *, optimized=True, fused_kernels=False,
                   decode_fastpath=False, attention_tp_size=None, ep_fused_moe=False,
                   ep_attention_dp=False, expert_options=None):
    from ember.execution.planning import ExpertOptions
    expert_options = expert_options or ExpertOptions.resolve(ep_attention_dp, ep_fused_moe)
    attention_tp_size = attention_tp_size or collective.world_size
    config = local_config(config, attention_tp_size)
    if decode_fastpath:
        from .tp_fastpath import VocabParallelModel
        model = VocabParallelModel(config, collective, fused_kernels)
    else:
        model_type, model_options = DenseForCausalLM, {}
        if ep_attention_dp and expert_options.vocab_shard:
            from .tp_fastpath import EPVocabParallelModel
            model_type, model_options = EPVocabParallelModel, {'collective': collective}
        ep_execution = (ep_attention_dp and ep_fused_moe and config.head_dim == 128
                        and config.rope_scaling is None
                        and expert_options.residual_fusion)
        if ep_execution:
            from .tp_fastpath import ResidualBackbone
            model = model_type(config, backbone_type=ResidualBackbone, **model_options)
            model.model.fused = fused_kernels
            model.model.round_residual = True
            model.ep_execution_contract = {
                'version': 4, 'residual': 'shared-delayed-add-norm-bf16-cute-vector8',
                'prepare': 'shared-qk-norm-rope-kv-cute-order', 'phases': ['prefill', 'decode']}
        else:
            model = model_type(config, **model_options)
        if ep_attention_dp:
            model.greedy_output = True
    for index, layer in enumerate(model.model.layers):
        if optimized:
            layer.self_attn = PackedAttention(config, fused_kernels)
            if not (hasattr(config, 'sparse_layer') and config.sparse_layer(index)):
                layer.mlp = PackedMLP(config, fused_kernels)
        if hasattr(config, 'sparse_layer') and config.sparse_layer(index):
            from .expert_parallel import ExpertParallelMLP
            layer.mlp = ExpertParallelMLP(config, collective, fused_moe=ep_fused_moe,
                                          attention_dp=ep_attention_dp, expert_options=expert_options)
        if fused_kernels:
            layer.input_layernorm = FusedRMSNorm(config.hidden_size, config.rms_norm_eps)
            layer.post_attention_layernorm = FusedRMSNorm(config.hidden_size, config.rms_norm_eps)
            if config.qk_norm:
                layer.self_attn.q_norm = FusedRMSNorm(config.head_dim, config.rms_norm_eps)
                layer.self_attn.k_norm = FusedRMSNorm(config.head_dim, config.rms_norm_eps)
        for owner, name in ((layer.self_attn, "o_proj"), (layer.mlp, "down_proj")):
            if attention_tp_size == 1:
                continue
            if not hasattr(owner, name):
                continue
            original = getattr(owner, name)
            parallel = RowParallelLinear(original.in_features, original.out_features, bias=False)
            parallel.weight = original.weight
            parallel.collective = collective
            parallel.direct_reduce = decode_fastpath
            setattr(owner, name, parallel)
    if getattr(model, 'ep_execution_contract', None) is not None:
        from .prefill_prepare import prepare_prefill
        from functools import partial
        prepare = partial(prepare_prefill, exact_cute=True)
        for layer in model.model.layers:
            layer.self_attn.prefill_qkv_prepare = prepare
            layer.self_attn.decode_qkv_prepare = prepare
    if fused_kernels:
        model.model.norm = FusedRMSNorm(config.hidden_size, config.rms_norm_eps)
    return model


def allocate_dense_tp(config, collective, *, device="cuda", dtype=torch.bfloat16, optimized=True,
                      decode_fastpath=False, weight_packing=False, attention_tp_size=None,
                      ep_fused_moe=False, ep_attention_dp=False, on_storage=None, meta_model=None,
                      expert_options=None, prefill_aot=False, weight_layout=None, image_layout=False):
    """Publish stable parameters before binding operators and RoPE buffers."""
    profile = os.environ.get('EMBER_MODEL_STAGE_PROFILE') == '1'
    if profile:
        started = time.perf_counter()
    model = meta_model
    if model is None:
        with torch.device("meta"):
            model = build_tp_model(config, collective, optimized=optimized,
                                   fused_kernels=optimized and str(device).startswith('cuda') and dtype == torch.bfloat16,
                                   decode_fastpath=decode_fastpath, attention_tp_size=attention_tp_size,
                                   ep_fused_moe=ep_fused_moe, ep_attention_dp=ep_attention_dp,
                                   expert_options=expert_options)
    if profile:
        meta_done = time.perf_counter()
    model = model.to(dtype=dtype)
    if profile:
        cast_done = time.perf_counter()
    if weight_packing:
        from ember.weights.weight_layout import WeightLayout
        from ember.resources.resource_runtime import workspace_scope
        if config.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        if weight_layout is None:
            model.weight_layout = WeightLayout(model, workspace_scope(), device)
        else:
            weight_layout.attach(model)
            model.weight_layout = weight_layout
        # Only buffers remain meta. Parameter views already own their final storage.
        for module in model.modules():
            for name, buffer in module._buffers.items():
                if image_layout and name == 'inv_freq':
                    # Both image entry points use fused QK/RoPE with scalar theta.
                    module._buffers[name] = None
                elif buffer is not None:
                    module._buffers[name] = torch.empty_like(buffer, device=device)
    else:
        model = model.to_empty(device=device)
        if config.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
    if profile:
        storage_done = time.perf_counter()
    if on_storage is not None:
        on_storage(model)
    if profile:
        norm_started = time.perf_counter()
    if optimized and str(device).startswith('cuda') and dtype == torch.bfloat16:
        from .prepared_norm import PreparedNorm
        exact_cute = (config.model_type == 'qwen3' and (prefill_aot or collective.world_size in (1, 4))
            and (config.hidden_size, config.intermediate_size, config.num_hidden_layers,
                 config.num_attention_heads, config.num_key_value_heads, config.head_dim)
                == (5120, 25600, 64, 64, 8, 128))
        model.prepared_norm = PreparedNorm(device, exact_cute=exact_cute)
        for module in model.modules():
            if isinstance(module, FusedRMSNorm):
                module.prepared = model.prepared_norm
    if profile:
        norm_done = time.perf_counter()
    if not image_layout:
        for layer in model.model.layers:
            layer.self_attn.inv_freq = rope_frequencies(config, device=device)
    model = model.eval()
    if profile:
        done = time.perf_counter()
        model.startup_breakdown = {
            'meta_build': meta_done - started,
            'dtype_cast': cast_done - meta_done,
            'storage': storage_done - cast_done,
            'storage_callback': norm_started - storage_done,
            'prepared_norm': norm_done - norm_started,
            'rope_and_eval': done - norm_done,
        }
    return model


def expected_checkpoint_tensors(model):
    config = model.config
    parameters = dict(model.named_parameters())
    expected = set()
    for name in parameters:
        if '.mlp.experts.gate_up_proj' in name:
            prefix = name.replace('.experts.gate_up_proj', '.experts')
            expected.update(f'{prefix}.{expert}.{part}_proj.weight'
                            for expert in range(config.num_experts) for part in ('gate', 'up'))
        elif '.mlp.experts.down_proj' in name:
            prefix = name.replace('.experts.down_proj', '.experts')
            expected.update(f'{prefix}.{expert}.down_proj.weight'
                            for expert in range(config.num_experts))
        elif '.qkv_proj.' in name:
            expected.update(name.replace('.qkv_proj.', f'.{part}_proj.') for part in ('q', 'k', 'v'))
        elif '.gate_up_proj.' in name:
            expected.update(name.replace('.gate_up_proj.', f'.{part}_proj.') for part in ('gate', 'up'))
        else:
            expected.add(name)
    return expected


def checkpoint_shards(directory, model, collective, *, optimized=True, decode_fastpath=False,
                      attention_tp_size=None, weight_index=None):
    """Yield CPU checkpoint shards and destination descriptors; never submit CUDA work."""
    from safetensors import safe_open

    directory = Path(directory)
    config = model.config
    attention_tp_size = attention_tp_size or collective.world_size
    parameters = dict(model.named_parameters())
    expected = expected_checkpoint_tensors(model)
    # Bind checkpoint indices to the very same expert intervals as inference.
    expert_ranges = {}
    if hasattr(config, 'num_experts'):
        expert_ranges = {name: (module.expert_start, module.expert_count)
                         for name, module in model.named_modules() if hasattr(module, 'expert_start')}
    loaded = set()
    with torch.no_grad():
        for path in sorted(directory.glob("*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as source:
                for key in source.keys():
                    name = "model.embed_tokens.weight" if config.tie_word_embeddings and key == "lm_head.weight" else key
                    if name not in expected:
                        raise ValueError(f"unexpected checkpoint tensor: {name}")
                    expert = EXPERT_KEY.fullmatch(name)
                    if expert:
                        prefix, global_index, part = expert.group(1), int(expert.group(2)), expert.group(3)
                        first, local_count = expert_ranges[prefix]
                        loaded.add(name)
                        if not first <= global_index < first + local_count:
                            continue
                        local_index = global_index - first
                        if part == 'down':
                            target = f'{prefix}.experts.down_proj'
                            rows = (slice(local_index, local_index + 1), slice(None), slice(None))
                        else:
                            target = f'{prefix}.experts.gate_up_proj'
                            if parameters[target].ndim == 5:
                                half = 1 if part == 'gate' else 0
                                rows = (slice(local_index, local_index + 1), slice(None),
                                        slice(half, half + 1), slice(None), slice(None))
                            else:
                                offset = 0 if part == 'gate' else config.moe_intermediate_size
                                rows = (slice(local_index, local_index + 1),
                                        slice(offset, offset + config.moe_intermediate_size), slice(None))
                        tensor = source.get_slice(key)[:].unsqueeze(0)
                        if part != 'down' and parameters[target].ndim == 5:
                            tensor = tensor.reshape(1, config.moe_intermediate_size // 32, 1,
                                                    32, config.hidden_size)
                        if tuple(tensor.shape) != tuple(parameters[target][rows].shape):
                            raise ValueError(f'EP shape mismatch for {name}')
                        if weight_index is not None:
                            weight_index.add(path, key, None, target, rows, tensor, False)
                        yield target, rows, tensor, False
                        continue
                    view = source.get_slice(key)
                    vocab_shard = ((decode_fastpath and name in ('model.embed_tokens.weight', 'lm_head.weight'))
                                   or (getattr(model, 'ep_vocab_shard', False) and name == 'lm_head.weight'))
                    if vocab_shard:
                        from .tp_fastpath import vocab_partition_width
                        width = vocab_partition_width(config.vocab_size, collective.world_size)
                        start = min(collective.rank * width, config.vocab_size)
                        bounds = (slice(start, min(start + width, config.vocab_size)), slice(None))
                    else:
                        bounds = shard_bounds(name, view.get_shape(),
                                              0 if attention_tp_size == 1 else collective.rank,
                                              attention_tp_size)
                    tensor = view[bounds]
                    target, rows = packed_parameter(name, model.config) if optimized else (name, slice(None))
                    shape = parameters[target].shape
                    expected_rows = shape[0] if rows.stop is None else rows.stop - (rows.start or 0)
                    expected_shape = (expected_rows, *shape[1:])
                    if not vocab_shard and tuple(tensor.shape) != expected_shape:
                        raise ValueError(f"TP shape mismatch for {name}")
                    if vocab_shard and (tensor.shape[0] > expected_rows or tensor.shape[1:] != shape[1:]):
                        raise ValueError(f"TP shape mismatch for {name}")
                    if weight_index is not None:
                        weight_index.add(path, key, bounds, target, rows, tensor, vocab_shard)
                    yield target, rows, tensor, vocab_shard
                    loaded.add(name)
    if loaded != expected:
        raise ValueError(f"missing checkpoint tensors: {sorted(expected - loaded)[:8]}")


def fill_dense_tp_weights(directory, model, collective, *, optimized=True, decode_fastpath=False,
                          attention_tp_size=None):
    """Fill existing parameter storage; no forward is valid until this returns."""
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for target, rows, tensor, vocab_shard in checkpoint_shards(
                directory, model, collective, optimized=optimized, decode_fastpath=decode_fastpath,
                attention_tp_size=attention_tp_size):
            destination = parameters[target][rows]
            if vocab_shard:
                destination.zero_()
                destination = destination[:tensor.shape[0]]
            destination.copy_(tensor)
    return model.eval()


def load_dense_tp(directory, config, collective, *, device="cuda", dtype=torch.bfloat16,
                  optimized=True, decode_fastpath=False, weight_packing=False,
                  attention_tp_size=None, ep_fused_moe=False, ep_attention_dp=False,
                  expert_options=None):
    model = allocate_dense_tp(config, collective, device=device, dtype=dtype,
                              optimized=optimized, decode_fastpath=decode_fastpath, weight_packing=weight_packing,
                              attention_tp_size=attention_tp_size, ep_fused_moe=ep_fused_moe,
                              ep_attention_dp=ep_attention_dp, expert_options=expert_options)
    return fill_dense_tp_weights(directory, model, collective, optimized=optimized,
                                  decode_fastpath=decode_fastpath,
                                  attention_tp_size=attention_tp_size)
