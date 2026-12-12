"""Backend initialization protocol. Extending a backend does not change GraphManager."""
import os

from .init_contract import InitContract, InitResource, BoundInitPlan


def initialization_contract(config):
    pure_ep = (config.world_size == 4 and config.attention_tp_size == 1
               and not config.decode_fastpath and not config.decode_fusion)
    if not (config.mode in ('save', 'load') and config.world_size in (1, 4)
            and (config.decode_fastpath or pure_ep) and config.dtype == 'bfloat16'
            and config.attention == 'flashinfer'):
        return None
    if config.decode_fusion:
        backend = 'bf16-fused-tp'
        revision = 2
    elif os.environ.get('EMBER_NONFUSED_INIT_PLAN') == '1':
        # Experimental qualification: the same SAVE/LOAD protocol, but a
        # distinct archive contract until full-model GPU acceptance.
        backend = ('bf16-paged-ep4' if pure_ep else
                   'bf16-paged-tp1' if config.world_size == 1 else 'bf16-paged-tp')
        revision = 2 if os.environ.get('EMBER_PREFILL_INIT_PLAN') == '1' and config.prefill_graphs else 1
    else:
        return None
    return InitContract(backend, revision, (
        InitResource('modules', 'archive-fatbins'),
        InitResource('model-kv', 'stable-storage', ('modules',)),
        InitResource('collective', 'current-process-peers', ('model-kv',)),
        InitResource('workspace', 'explicit-cublas', ('collective',)),
        InitResource('lazy-allocations', 'driver-event-replay', ('workspace',)),
        InitResource('mutable-state', 'zero-kv-and-collective', ('lazy-allocations',)),
    ))


def bind_initialization(config, cache, collective):
    contract = initialization_contract(config)
    if contract is None:
        return None
    def prepare():
        import foundry
        import torch
        with torch.cuda.stream(collective.stream):
            foundry.preallocate_cublas_workspaces()
    def reset():
        import torch
        with torch.cuda.stream(collective.stream):
            cache.zero()
        collective.reset_for_restore()
    return BoundInitPlan(contract, prepare, reset)
