"""Current tensor sources for one fixed Qwen3 BF16 TP4 graph-63 bucket.

The caller supplies already-prepared owners and a real owner pin. This module
never constructs a decode graph runner, plans attention, or calls the model.
CPU checks do not attest CUDA readiness or a capture-free preparation path.
"""
from __future__ import annotations

from ember.bindings.binding_identity import BindingScope
from ember.bindings.current_tensor_resources import (
    CurrentTensorResources, TensorSource, _snapshot,
)
from ember.bindings.gemm_calls import TensorView


_INPUTS = {
    'input_ids': 'int64',
    'positions': 'int64',
    'req_pool_indices': 'int64',
    'seq_lens': 'int64',
    'out_cache_loc': None,  # Depends on the configured cache-location dtype.
}
_EMBED = 'model.embed_tokens.weight'
_VOCAB = 151936


def _field(owner, name):
    try:
        value = getattr(owner, name)
    except (AttributeError, TypeError) as error:
        raise ValueError(f'missing current owner field: {name}') from error
    if value is None:
        raise ValueError(f'missing current owner field: {name}')
    return value


def _same(current, expected, label):
    if current is not expected:
        raise ValueError(f'current owner changed: {label}')


def _snapshot_of(name, getter, device):
    return _snapshot(TensorSource(name, getter), device)


class Graph63FrameworkResources(CurrentTensorResources):
    """A guarded catalog plus the graph-63 owner and output-view contract."""

    def __init__(self, scope, sources, *, runner, decode_owner, pin, epoch,
                 model, model_config, hf_config, kv_pool, req_pool, buffers, output_owner,
                 output_backing, device):
        self.runner = runner
        self.decode_owner = decode_owner
        self.pin = pin
        self.epoch = epoch
        self._owners = (model, kv_pool, req_pool, buffers, output_owner)
        self._model_config = model_config
        self._hf_config = hf_config
        self._output_backing = output_backing
        self._require_owners(scope)
        super().__init__(scope, sources, device=device)
        self._require_owners(scope)

    def _require_owners(self, scope):
        _same(_field(self.runner, 'model'), self._owners[0], 'model')
        _same(_field(self.runner, 'model_config'), self._model_config, 'model config')
        _same(_field(self._model_config, 'hf_config'), self._hf_config, 'HF config')
        if (getattr(self._hf_config, 'model_type', None) != 'qwen3' or
                getattr(self._hf_config, 'num_hidden_layers', None) != 64 or
                getattr(self._model_config, 'hidden_size', None) != 5120 or
                getattr(self._model_config, 'vocab_size', None) != _VOCAB or
                str(getattr(self._model_config, 'dtype', None)) != 'torch.bfloat16'):
            raise ValueError('current graph-63 model config ABI changed')
        _same(_field(self.runner, 'token_to_kv_pool'), self._owners[1], 'KV pool')
        _same(_field(self.runner, 'req_to_token_pool'), self._owners[2], 'request pool')
        _same(_field(self.decode_owner, 'buffers'), self._owners[3], 'decode buffers')
        _same(_field(self.runner, 'graph_shared_output'), self._owners[4], 'output owner')
        backing = getattr(self._owners[4], '_logits_buffers', None)
        if not isinstance(backing, dict) or backing.get(_VOCAB) is not self._output_backing:
            raise ValueError('current logits output owner backing changed')
        self.pin.scope.require_same(scope)
        if (self.pin.runner is not self.runner or
                self.pin.decode_owner is not self.decode_owner or
                type(self.pin.epoch) is not int or self.pin.epoch != self.epoch or
                self.pin.live is not True):
            raise ValueError('graph-63 owner pin/epoch changed or expired')
        check = getattr(self.pin, 'require_current', None)
        if not callable(check):
            raise ValueError('missing graph-63 owner pin check')
        check(scope, self.epoch)

    def _check_current_tensors(self):
        self._require_owners(self.scope)
        super()._check_current_tensors()
        self._require_owners(self.scope)

    def require_current(self, scope):
        self._require_owners(scope)
        super().require_current(scope)

    def require_live(self, scope):
        """Let Runtime hold this catalog only while the external pin is live."""
        self.require_current(scope)

    def output_view(self, scope):
        """Return the first logits row, with the fixed graph-63 output ABI."""
        self.require_current(scope)
        snap = self._snapshots['output.logits']
        offset = (0 if self._sources['output.logits'].alias_of is not None
                  else snap.offset_bytes)
        return TensorView('output.logits', offset, (1, _VOCAB),
                          (snap.stride[0], snap.stride[1]), 'float32')


def build_graph63_framework_resources(scope: BindingScope, *, runner,
                                      decode_owner, pin, weight_names,
                                      device=None) -> Graph63FrameworkResources:
    """Bind explicit prepared SGLang-like owners; never prepare them here.

    ``pin`` must be a Framework-owned, live lease with ``scope``, ``epoch``,
    ``runner``, ``decode_owner`` and ``require_current(scope, epoch)``. The
    method must prevent mutation of all owners through graph drain/destroy;
    this CPU adapter only checks its attestation and current object identities.
    ``weight_names`` is a semantic list, with no pointers or rank payload.
    """
    if not isinstance(scope, BindingScope):
        raise ValueError('expected BindingScope')
    scope.validate()
    if scope.world_size != 4 or scope.rank not in range(4):
        raise ValueError('graph 63 requires TP4 scope')
    device = f'cuda:{scope.device}' if device is None else device
    if device not in ('cpu', f'cuda:{scope.device}'):
        raise ValueError('invalid graph-63 device')

    model = _field(runner, 'model')
    cfg = _field(runner, 'model_config')
    hf = _field(cfg, 'hf_config')
    if (getattr(hf, 'model_type', None) != 'qwen3' or
            getattr(hf, 'num_hidden_layers', None) != 64 or
            getattr(cfg, 'hidden_size', None) != 5120 or
            getattr(cfg, 'vocab_size', None) != _VOCAB or
            str(getattr(cfg, 'dtype', None)) != 'torch.bfloat16'):
        raise ValueError('graph 63 requires Qwen3-32B BF16 64-layer model')
    kv_pool = _field(runner, 'token_to_kv_pool')
    req_pool = _field(runner, 'req_to_token_pool')
    buffers = _field(decode_owner, 'buffers')
    output_owner = _field(runner, 'graph_shared_output')
    epoch = _field(pin, 'epoch')
    if type(epoch) is not int or epoch < 0:
        raise ValueError('invalid owner epoch')
    if (getattr(pin, 'scope', None) != scope or
            getattr(pin, 'runner', None) is not runner or
            getattr(pin, 'decode_owner', None) is not decode_owner or
            getattr(pin, 'live', None) is not True):
        raise ValueError('owner pin scope/identity mismatch')
    check_pin = getattr(pin, 'require_current', None)
    if not callable(check_pin):
        raise ValueError('missing graph-63 owner pin check')
    check_pin(scope, epoch)

    if (not isinstance(weight_names, (tuple, list)) or len(weight_names) != 385 or
            any(not isinstance(n, str) or not n or n == _EMBED or
                not n.endswith('.weight') or ':' in n for n in weight_names) or
            len(set(weight_names)) != 385):
        raise ValueError('expected 385 distinct semantic weight names plus embedding')
    names = tuple(weight_names) + (_EMBED,)
    named = dict(model.named_parameters())
    if any(name not in named for name in names):
        raise ValueError('missing current model weight')
    sources = []
    for name in names:
        getter = lambda n=name: runner.model.get_parameter(n)
        snap = _snapshot_of('weight:' + name, getter, device)
        if snap.dtype != 'bfloat16':
            raise ValueError(f'wrong current weight dtype: {name}')
        sources.append(('weight:' + name, getter, snap))

    if (getattr(kv_pool, 'start_layer', None) != 0 or
            getattr(kv_pool, 'layer_num', None) != 64 or
            getattr(kv_pool, 'kv_cache_layout', None) != 'nhd' or
            getattr(kv_pool, 'is_quantized_kv_cache', None) is not False or
            getattr(kv_pool, 'layer_transfer_counter', None) is not None or
            str(getattr(kv_pool, 'store_dtype', None)) != 'torch.bfloat16' or
            str(getattr(kv_pool, 'dtype', None)) != 'torch.bfloat16'):
        raise ValueError('unsupported or unready graph-63 KV pool')
    if (len(_field(kv_pool, 'k_buffer')) != 64 or
            len(_field(kv_pool, 'v_buffer')) != 64):
        raise ValueError('expected 64 current KV pairs')
    for layer in range(64):
        pair = []
        for key, field in (('k', 'k_buffer'), ('v', 'v_buffer')):
            name = f'kv.{key}.{layer}'
            getter = lambda i=layer, f=field: getattr(runner.token_to_kv_pool, f)[i]
            snap = _snapshot_of(name, getter, device)
            if snap.dtype != 'bfloat16' or len(snap.shape) != 3:
                raise ValueError(f'unsupported current KV layout: {name}')
            pair.append(snap)
            sources.append((name, getter, snap))
        if pair[0].shape != pair[1].shape:
            raise ValueError(f'mismatched current KV pair: {layer}')

    req_getter = lambda: runner.req_to_token_pool.req_to_token
    req_snap = _snapshot_of('req_to_token', req_getter, device)
    if req_snap.dtype not in ('int32', 'int64') or len(req_snap.shape) != 2:
        raise ValueError('unsupported current request map')
    sources.append(('req_to_token', req_getter, req_snap))

    for field, expected_dtype in _INPUTS.items():
        name = 'decode.' + field
        getter = lambda f=field: getattr(decode_owner.buffers, f)
        snap = _snapshot_of(name, getter, device)
        if ((expected_dtype and snap.dtype != expected_dtype) or
                (field == 'out_cache_loc' and snap.dtype not in ('int32', 'int64')) or
                len(snap.shape) != 1):
            raise ValueError(f'unsupported current decode input: {field}')
        sources.append((name, getter, snap))

    logits_getter = lambda: decode_owner.buffers.next_token_logits_buffer
    logits = _snapshot_of('output.logits', logits_getter, device)
    backing = getattr(output_owner, '_logits_buffers', None)
    if not isinstance(backing, dict) or _VOCAB not in backing:
        raise ValueError('missing current logits output owner')
    backing_snap = _snapshot_of('output.owner', lambda: backing[_VOCAB], device)
    if (logits.dtype != 'float32' or len(logits.shape) != 2 or
            logits.shape[0] < 1 or logits.shape[1] != _VOCAB or
            logits.stride != (_VOCAB, 1) or
            logits.data_address != backing_snap.data_address or
            logits.storage_token != backing_snap.storage_token or
            logits.storage_nbytes != backing_snap.storage_nbytes or
            backing_snap.shape[0] < logits.shape[0]):
        raise ValueError('logits view is not owned by current shared output')
    sources.append(('output.logits', logits_getter, logits))

    # Give a shared storage exactly one root lease and name every other tensor
    # as an alias. In particular, fused K/V and tied weights are explicit.
    roots = {}
    declared = []
    for name, getter, snap in sources:
        key = (snap.storage_token, snap.storage_address, snap.storage_nbytes)
        root = roots.get(key)
        if root is None:
            roots[key] = name
        declared.append(TensorSource(name, getter, alias_of=root))
    return Graph63FrameworkResources(
        scope, declared, runner=runner, decode_owner=decode_owner, pin=pin,
        epoch=epoch, model=model, model_config=cfg, hf_config=hf,
        kv_pool=kv_pool, req_pool=req_pool,
        buffers=buffers, output_owner=output_owner,
        output_backing=backing[_VOCAB], device=device,
    )
