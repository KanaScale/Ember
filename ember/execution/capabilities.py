"""CPU-only facts about a worker group, independent of outer replica count.

Keep readiness decisions out of the execution loop. Archive-bound choices
belong to GroupPlan, while host, peer and scratch bindings are process local.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionCapabilities:
    owner_prefill: bool
    dense_prefill: bool
    staged_rows: bool
    physical_kv: bool
    reduction: str

    @classmethod
    def resolve(cls, config):
        owner = config.ep_attention_dp and config.ep_fused_moe and config.attention == 'flashinfer'
        dense = config.decode_fastpath and config.operator_resources and not config.decode_fusion
        return cls(owner_prefill=owner,
                   dense_prefill=dense and config.prefill_graphs and config.prefill_qkv_fusion,
                   staged_rows=config.worker_prepare_overlap and not config.mixed_backbone
                   and not config.ep_attention_dp,
                   physical_kv=config.device_memory_budget_mib > 0,
                   reduction=reduction_backend(config.world_size))


def reduction_backend(width):
    # Archive contract of the qualified symmetric-memory kernels. A multicast
    # plan requires a live multicast address at rendezvous on every LOAD.
    return {1: 'local', 2: 'two_shot', 4: 'multimem'}[width]


SMALL_REDUCTION_BYTES = 64 * 1024


def small_reduction(backend, fastpath, expert, push):
    if backend == 'local':
        return 'local'
    if push:
        return 'push'
    if fastpath:
        return 'one_shot'
    if expert:
        if backend != 'multimem':
            raise ValueError('expert one-shot requires multicast')
        return 'multimem_one_shot'
    return backend


def decision(value, reason):
    return {'enabled': bool(value), 'reason': reason}


def optimization_report(config, startup, attention, collective, stages, graphs):
    """Expose bound choices in both SAVE receipts and LOAD execution_stats."""
    from .policy import schedule_report
    pipeline = stages.get('weight_pipeline', {})
    indexed = pipeline.get('indexed', False)
    direct = pipeline.get('file_reads', False)
    prime = 'prime_eager' in graphs.materialize_seconds
    phase = 'weight transfer' if graphs.prime_after_restore else 'graph construction'
    if config.mode != 'load':
        why = 'LOAD only'
    elif not startup.artifacts.prefill_init:
        why = 'live prefill initialization'
    elif not (startup.preload_host and (startup.artifacts.flashinfer_aot or
              (startup.artifacts.prefill_aot and config.operator_backend == 'vllm')) and
              config.capabilities.dense_prefill and startup.transfer):
        why = 'requires dense FlashInfer AOT and overlapped transfer'
    else:
        why = 'disabled by EMBER_TP_PRIME'
    return {
        'version': 1,
        'attention': 'vllm-fa3' if getattr(config, 'operator_backend', 'ember') == 'vllm' else attention.name,
        'tensor_core': decision(attention.tensor_core, 'qualified local geometry' if attention.tensor_core
                                else 'saved SIMT or unqualified local geometry/backend'),
        'shared_scratch': decision(attention.shared_float, 'serial scratch' if attention.shared_float
                                   else 'dedicated scratch layout'),
        'shared_blas': decision(config.shared_blas_workspace and config.memory_isolation != 'blas',
                                'dedicated bound slot' if config.memory_isolation == 'blas' else
                                'bound compute slot' if config.shared_blas_workspace else 'not requested'),
        'prime_prefill': decision(prime, phase if prime else why),
        'early_backend': decision(startup.early_backend, 'host imports' if startup.early_backend
                                  else 'prioritize local weight transfer' if startup.on_storage and
                                  collective.algorithm == 'local' else 'requires enabled overlap and dense FlashInfer AOT'),
        'weight_index': decision(indexed or 'weight_index' in stages,
                                 'bound' if indexed else 'exported' if 'weight_index' in stages else 'no index bound'),
        'file_reads': decision(direct, 'native file spans' if direct else 'mapped weights or no file reader'),
        'weight_gather': decision(pipeline.get('dp_peer_bytes', 0), 'peer stripes' if pipeline.get('dp_peer_bytes')
                                  else 'no bound replica stripes'),
        'communication': collective.routes(),
        'schedule': schedule_report(config),
    }
