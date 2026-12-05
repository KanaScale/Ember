"""Backend initialization protocol. Extending a backend does not change GraphManager."""
from .init_contract import InitContract, InitResource, BoundInitPlan


def initialization_contract(config):
    # Only this backend has a qualified allocation-only LOAD protocol today.
    if not (config.mode in ('save', 'load') and config.world_size == 4
            and config.decode_fusion and config.attention == 'flashinfer'):
        return None
    return InitContract('bf16-fused-tp', 2, (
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
            cache.key.zero_()
            cache.value.zero_()
        collective.reset_for_restore()
    return BoundInitPlan(contract, prepare, reset)
