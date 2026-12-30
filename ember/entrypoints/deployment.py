"""Plan once for SAVE. LOAD reuses the recorded ABI without probing CUDA on the coordinator."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

from ember.distributed.topology import ParallelTopology

# Only declarative fields may come from an archive. Library paths, Python modules and
# device selection always belong to the current installation.
_CAPTURED = """
    max_context max_batch block_size num_blocks base_addr region_size dtype attention operator_backend
    fa3_decode_splits fa3_decode_schedule fa3_query_view decode_reduce_pdl
    prefill_chunk_size auto_kv_capacity elastic_kv device_memory_budget_mib
    decode_fastpath decode_fusion decode_reduce_norm borrow_reduce_output
    operator_resources weight_packing pack_tp_buffers shared_blas_workspace
    overlap_weight_loading prefill_decode_overlap worker_prepare_overlap
    prefill_graphs prefill_tail_graphs prefill_qkv_fusion prefill_kv_only
    coalesce_prefill coalesce_requests mixed_backbone ep_attention_dp ep_fused_moe ep_one_shot
""".split()
_RUNTIME = ('model', 'admission_window_ms', 'prefill_token_relay', 'mixed_forward',
            'batch_token_budget', 'ep_decode_relay', 'ep_prefill_dp')
_ROOT = Path(__file__).resolve().parents[2] / 'runtime'


@contextmanager
def environment(changes):
    # Child workers inherit the binding. Repeated CLI invocations must not share it.
    old = {key: os.environ.get(key) for key in changes}
    def apply(values):
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    try:
        apply(changes)
        yield
    finally:
        apply(old)


def _hardware(topology):
    """SAVE-only check of the selected devices, without importing torch or creating contexts."""
    try:
        import pynvml as nv
    except ImportError:
        return False
    try:
        groups = topology.device_groups(os.getenv('CUDA_VISIBLE_DEVICES', '').split(','))
        nv.nvmlInit()
        try:
            for devices in groups:
                handles = [nv.nvmlDeviceGetHandleByIndex(int(d)) if d.isdecimal()
                           else nv.nvmlDeviceGetHandleByUUID(d) for d in devices]
                if not all(tuple(nv.nvmlDeviceGetCudaComputeCapability(h)) == (9, 0)
                           and 'H20' in str(nv.nvmlDeviceGetName(h)).strip("'").split() for h in handles):
                    return False
                if any(nv.nvmlDeviceGetP2PStatus(a, b, nv.NVML_P2P_CAPS_INDEX_NVLINK)
                       != nv.NVML_P2P_STATUS_OK for i, a in enumerate(handles)
                       for j, b in enumerate(handles) if i != j):
                    return False
            return True
        finally:
            nv.nvmlShutdown()
    except (nv.NVMLError, ValueError):
        return False


def _qualified(args, topology):
    from ember.distributed.config import model_identity
    from ember.models.adapter import dense_operators, fusion_support
    from ember.resources.workspace_plan import attention_policy, qualified_backend_files
    from ember.execution.decode_buckets import DecodeBuckets
    from importlib.metadata import version

    if (args.dtype != 'bfloat16' or args.attention not in (None, 'flashinfer', 'auto')
            or args.decode_fusion or args.mixed_backbone or args.fa3_fence or args.lora_graph
            or args.lora or args.lora_adapter or args.kv_dtype == 'fp8' or args.attention_windows
            or args.graph_prefill or args.full_prefill or args.block_size != 16
            or os.getenv('EMBER_PACKED_WEIGHTS') == '1'
            or not args.model or not (Path(args.model)/'config.json').is_file()):
        return None
    model = model_identity(args.model)
    if any(model.get(k) for k in ('quantization_config', 'ember_vision', 'ember_experts',
                                  'attention_bias', 'rope_scaling', 'use_sliding_window')):
        return None
    ops = dense_operators(None, model['model_type'])
    if not (_hardware(topology) and qualified_backend_files()):
        return None
    torch_version = version('torch')
    shape = tuple(model.get(k) for k in ('hidden_size', 'intermediate_size', 'num_hidden_layers',
                                         'num_attention_heads', 'num_key_value_heads', 'head_dim'))
    if ops.get('ffn') == 'expert':
        if (torch_version == '2.14.1+cu130' and topology.pure_ep and topology.group_size == 4 and args.max_batch == 16
                and args.max_context == 4096 and args.prefill_chunk_size in (None, 2048)
                and shape == (2048, 6144, 48, 32, 4, 128) and model.get('num_experts') == 128):
            return 'expert'
        return None
    # Match the exported RMSNorm ABI and the worker's actual rank-local attention contract.
    if (args.ep_size or not all(fusion_support(ops).values()) or model.get('tie_word_embeddings')
            or shape != (5120, 25600, 64, 64, 8, 128)):
        return None
    chunk = args.prefill_chunk_size if args.prefill_chunk_size is not None else (2048 if topology.tp == 1 else 128)
    signature = (topology.tp, args.max_batch, args.max_context, args.block_size, chunk,
                 shape[3]//topology.tp, shape[4]//topology.tp, shape[5],
                 'torch.'+args.dtype, True, (9, 0), torch_version)
    sizes = 'step4' if args.decode_buckets == ['step4'] else tuple(map(int, args.decode_buckets))
    if attention_policy(DecodeBuckets.resolve(args.max_batch, sizes).sizes, signature).tensor_core:
        return 'dense'
    return None


def _save(a, default, flag, library):
    topo = ParallelTopology(a.dp_size, a.tp_size, a.ep_size)
    family = _qualified(a, topo)
    if not family:
        print('Ember SAVE: no qualified automatic layout, retaining requested settings', file=sys.stderr)
        return
    expert = family == 'expert'
    multi = topo.tp > 1
    multicast = topo.tp == 4
    if not expert and not default('decode_fastpath', True):
        return
    default('prefill_chunk_size', 2048 if expert or not multi else 128)
    default('num_blocks', 1 + min(16, a.max_batch) * (a.max_context // a.block_size))
    overlap = default('overlap_weight_loading', True)
    init = flag('NONFUSED_INIT_PLAN', overlap or topo.group_size != 2)
    indexed = flag('WEIGHT_INDEX', init and overlap)
    if expert:
        fused = default('ep_fused_moe', True)
        owner = default('ep_attention_dp', fused)
        default('ep_one_shot', owner and fused)
        default('ep_decode_relay', owner)
        if owner and fused:
            for key in ('EP_EXECUTION_FUSION', 'EP_SMALL_EXPERTS', 'EP_INPUT_STAGING', 'EP_VOCAB_SHARD'):
                flag(key, True)
            flag('EP_PLAN_REUSE', True)
            flag('MOE_AOT', init and os.getenv('EMBER_EP_EAGER_PREFILL') != '1')
            if default('coalesce_prefill', True):
                default('coalesce_requests', 16)
        return

    resources = default('operator_resources', True)
    packed = default('weight_packing', multi)
    comm = default('pack_tp_buffers', multicast)
    default('decode_reduce_norm', multicast)
    default('auto_kv_capacity', multi)
    default('elastic_kv', multi)
    blas = os.getenv('EMBER_BLAS_WORKSPACE_LIBRARY', _ROOT/'compute_workspace/build/ember_blas_workspace.so')
    default('shared_blas_workspace', resources and multicast and Path(blas).is_file())
    default('score_graph', resources and multicast)
    parallel = default('prefill_decode_overlap', resources)
    worker = default('worker_prepare_overlap', resources)
    graphs = default('prefill_graphs', parallel and worker)
    default('prefill_tail_graphs', graphs)
    qkv = default('prefill_qkv_fusion', resources)
    default('prefill_kv_only', qkv)
    relay = default('prefill_token_relay', True)
    mixed = default('mixed_forward', parallel and relay and not a.mixed_prefill_tokens)
    if default('coalesce_prefill', graphs):
        n = default('coalesce_requests', 16 if multi else 1)
        if mixed:
            default('batch_token_budget', min(n, a.max_batch) * a.prefill_chunk_size)
    if multi:
        default('admission_window_ms', 4)
    prefill = flag('PREFILL_INIT_PLAN', init and graphs)
    cute = (os.getenv('EMBER_EXACT_CUTE_NORM', '1') == '1' and os.getenv('FLASHINFER_USE_CUDA_NORM') != '1'
            and os.getenv('CUTE_DSL_ARCH', 'sm_90a') == 'sm_90a')
    external = a.operator_backend == 'vllm'
    aot = flag('PREFILL_AOT', prefill and qkv and (cute or external))
    dense_aot = aot if external else flag('FLASHINFER_AOT', aot)
    image = flag('EXECUTION_IMAGE', multi and indexed and packed and parallel and dense_aot
                 and os.getenv('EMBER_WEIGHT_TRANSFER_PLAN', '1') == '1' and bool(library))
    if image:
        flag('RESIDENT_WEIGHTS', True)
        flag('IMAGE_STARTUP', 'full' if comm else 'operators')
    print(f'Ember SAVE: TP{topo.tp}, init={init}, prefill_aot={aot}, weight_index={indexed}, '
          f'image={image}, shared_blas={a.shared_blas_workspace}', file=sys.stderr)


def _load(a, default, flag, library):
    path = Path(a.archive) / 'complete.json'
    if not path.is_file():
        return
    record = json.loads(path.read_bytes())
    if record.get('format') == 'ember-dp-v1':
        default('dp_size', record['dp_size'])
        record = json.loads((path.parent/'dp_0/complete.json').read_bytes())
    if record.get('format') != 'ember-tp-v2':
        return
    saved = record['identity']['configuration']
    width = saved['world_size']
    default('tp_size', saved.get('attention_tp_size') or width)
    if saved.get('attention_tp_size', width) < width:
        default('ep_size', width)
    for key in _CAPTURED:
        if key in saved:
            default(key, saved[key])
    if 'verification_shapes' in saved:
        default('verification_shape', saved['verification_shapes'])
    launch = record.get('launch', {})
    for key in _RUNTIME:
        if key in launch:
            default(key, launch[key])
    if (not a.prefill_token_relay or a.mixed_prefill_tokens) and not a.ep_attention_dp:
        default('mixed_forward', False)
    if not a.mixed_forward and not a.ep_attention_dp:
        default('batch_token_budget', 0)
    if not saved.get('restore_protocol') or a.decode_fusion:
        if not a.overlap_weight_loading:
            flag('WEIGHT_ON_STORAGE', False)
        return
    group = record.get('execution_plan', {}).get('payload', {}).get('group', {})
    startup = group.get('startup', {})
    flag('NONFUSED_INIT_PLAN', True)
    flag('PREFILL_INIT_PLAN', bool(startup.get('prefill_init')))
    flag('SAVED_PREFILL_PLANS', bool(startup.get('prefill_init')))
    if a.ep_attention_dp:
        flag('EP_PLAN_REUSE', True)
    if a.elastic_kv:
        flag('DECODE_LIVE_KV', True)
    transfer = flag('WEIGHT_TRANSFER_OVERLAP', a.overlap_weight_loading)
    direct = flag('WEIGHT_ON_STORAGE', transfer)
    early = os.getenv('EMBER_EARLY_CUDA_INIT', '1') == '1'
    flag('EARLY_MODEL_META', early and transfer)
    if not group.get('images') or startup.get('image_family'):
        return
    ready = (direct and early and os.getenv('EMBER_STARTUP_OVERLAP', '1') == '1'
             and os.getenv('EMBER_WEIGHT_TRANSFER_PLAN', '1') == '1'
             and os.getenv('EMBER_WEIGHT_RESTORE', 'root') == 'root')
    if flag('EXECUTION_IMAGE', ready):
        if not library:
            raise ValueError('image LOAD requires EMBER_WEIGHT_TRANSFER_LIBRARY or EMBER_EXECUTION_IMAGE=0')
        if 'image_compile_startup' in record['ranks'][0]['stages']:
            flag('IMAGE_STARTUP', 'full' if a.pack_tp_buffers else 'operators')
        flag('NATIVE_LOAD', launch.get('fixed_weights', False))


def configure(args, explicit):
    changes = {}

    def default(key, value):
        if key not in explicit:
            setattr(args, key, value)
        return getattr(args, key)

    def flag(name, value):
        name = 'EMBER_' + name
        if name not in os.environ:
            changes[name] = str(int(value)) if isinstance(value, bool) else value
        return os.getenv(name, changes.get(name)) == '1'

    if args.archive:
        library = os.getenv('EMBER_WEIGHT_TRANSFER_LIBRARY')
        if library is None:
            path = _ROOT/'weight_transfer/build/libember_transfer.so'
            if path.is_file():
                library = str(path)
        flag('TOKENIZER_OVERLAP', True)
        if args.mode == 'save':
            _save(args, default, flag, library)
        else:
            _load(args, default, flag, library)
            storage = changes.get('EMBER_WEIGHT_ON_STORAGE', os.getenv('EMBER_WEIGHT_ON_STORAGE'))
            if storage == '1' and library:
                changes['EMBER_WEIGHT_TRANSFER_LIBRARY'] = library
            elif storage == '0':
                changes['EMBER_WEIGHT_TRANSFER_LIBRARY'] = None
        if changes.get('EMBER_NONFUSED_INIT_PLAN', os.getenv('EMBER_NONFUSED_INIT_PLAN')) == '1':
            cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
            per_worker = max(1, cpus // max(1, args.dp_size * (args.ep_size or args.tp_size)))
            for key, n in (('EMBER_WORKER_CPU_THREADS', 4), ('EMBER_WEIGHT_CPU_THREADS', 8)):
                if key not in os.environ:
                    changes[key] = str(min(n, per_worker))
    return changes
