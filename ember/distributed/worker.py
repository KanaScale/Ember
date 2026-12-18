"""One GPU worker. Capture and restore are peers in the startup lifecycle."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import timedelta
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import time
import traceback

from .config import Lifecycle, ParallelConfig
from ember.execution.planning import GroupPlan


def _prepare_triton_key():
    started = time.perf_counter()
    from triton.runtime.cache import triton_key
    triton_key()
    return time.perf_counter() - started


def _prepare_backend_imports(rank):
    # Only import modules here. Foundry allocations, symmetric mappings and
    # actual MNNVL workspace binding must remain on the original worker thread.
    import torch
    start = time.perf_counter()
    torch.cuda.set_device(rank)
    import flashinfer.comm
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
    return time.perf_counter() - start


def run(connection, rank, config, identity, rendezvous, early_cuda=None,
        group_plan=None, saved_attention=None, replica_group=None, lora=None, adapters=None):
    from contextlib import ExitStack
    with ExitStack() as cleanup:
        return _run(connection, rank, config, identity, rendezvous, early_cuda, group_plan,
                    saved_attention, replica_group, cleanup, lora, adapters)


def _run(connection, rank, config, identity, rendezvous, early_cuda,
         group_plan, saved_attention, replica_group, cleanup, lora=None, adapters=None):
    from ember.execution.startup import StartupPlan
    audit = os.environ.get('EMBER_IMPORT_AUDIT') == '1'
    if audit:
        from ember.execution.startup import import_snapshot
        imports = dict(entry=import_snapshot())
    group_plan = group_plan or GroupPlan.resolve(config, identity['model']['model_type'],model=identity['model'])
    option = os.environ.get('EMBER_EXECUTION_IMAGE')
    if option not in (None, '0', '1'):
        raise ValueError('EMBER_EXECUTION_IMAGE must be 0 or 1')
    portable = group_plan.startup.image_family
    saving_image = config.mode == 'save' and (option == '1' or bool(portable))
    image_layout = saving_image or bool(group_plan.images)
    if config.mode == 'load' and option == '1' and not image_layout:
        raise ValueError('execution image requested without an image SAVE')
    use_image = config.mode == 'load' and image_layout and option != '0'
    if use_image and portable:
        # A portable SAVE also supports ordinary module binding when the
        # deployment has no native reader or intentionally disables overlap.
        from ember.execution.startup import can_bind_image
        use_image = can_bind_image(config,group_plan,os.environ,replica_group)
        if not use_image and option=='1':
            raise ValueError('explicit image LOAD requires direct indexed transfer')
    resident = early_cuda is not None and early_cuda[1].get('resident', False)
    deferred = resident and early_cuda[1].get('prepare_image', False)
    if resident and not (use_image and config.elastic_kv and config.prefill_decode_overlap):
        raise ValueError('resident workers require an image with elastic KV and private prefill')
    if config.mode == 'save' and os.environ.get('EMBER_RESIDENT_WEIGHTS') == '1' and not saving_image:
        raise ValueError('resident weights require an execution image SAVE')
    startup = StartupPlan.bind(config, group_plan.startup, early_cuda=early_cuda is not None, image=use_image)
    if replica_group is not None and not (startup.native_library and startup.artifacts.weight_index):
        raise ValueError('DP weight AllGather requires native indexed LOAD')
    prefill_init_plan = startup.artifacts.prefill_init
    prefill_aot = startup.artifacts.prefill_aot
    flashinfer_aot = startup.artifacts.flashinfer_aot
    ep_prefill_aot = (startup.artifacts.ep_prefill_aot and
                      (config.mode == 'save' or os.environ.get('EMBER_EP_PREFILL_AOT', '1') != '0'))
    phase = os.environ.get('EMBER_IMAGE_STARTUP', 'off')
    if phase not in ('off', 'comm', 'operators', 'full') or (phase != 'off' and not (saving_image or use_image)):
        raise ValueError('EMBER_IMAGE_STARTUP requires an execution image and off/comm/operators/full')
    if deferred and not (prefill_init_plan and config.prefill_graphs and config.uses_init_plan):
        raise ValueError('weightless preparation requires both initialization plans and prefill graphs')
    record_init = saving_image and phase != 'off'
    record_comm = record_init and config.pack_tp_buffers
    if record_init and not record_comm and phase != 'operators':
        raise ValueError('saving a communication plan requires packed TP buffers')
    bind_comm = use_image and phase in ('comm', 'full')
    bind_ops = use_image and phase in ('operators', 'full')
    from ember.graphs.persistence import RankArchive
    rank_archive = str(Path(config.archive) / f"rank_{rank}") if config.archive else None
    snapshot = RankArchive(rank_archive) if config.mode == 'load' else None
    restore, reason = startup.weight_restore(config, group_plan.weight_transfers, rank, replica_group,
                                             image=use_image)

    def open_image():
        from ember.execution.image import ExecutionImage, require_supported
        require_supported(config, group_plan, identity['model']['model_type'])
        if use_image:
            return ExecutionImage(snapshot, group_plan, rank)

    image = saved_layout = incoming = None
    primary = early_cuda[1].get('primary') if early_cuda is not None else None
    if primary is not None:
        if not use_image or restore != 'root':
            raise ValueError('native LOAD needs an execution image and direct root transfer: ' + reason)
        from ember.weights.weight_layout import WeightLayout
        from ember.weights.native_load import NativeLoad
        begin = time.perf_counter()
        image = open_image()
        image_time = time.perf_counter() - begin
        if not deferred:
            saved_layout = WeightLayout.restore(image.contracts['weight_layout'], snapshot.record['resources'])
            incoming = NativeLoad(primary, snapshot.path, config, group_plan, rank, saved_layout,
                                  hold=not resident)
            cleanup.callback(incoming.close)
        submitted = time.perf_counter() - begin

    prepare_key = config.mode == 'load' and not bind_ops and (prefill_aot or startup.artifacts.moe_aot)
    if prepare_key:
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(1, thread_name_prefix='ember-startup')
        key = pool.submit(_prepare_triton_key)
        pool.shutdown(wait=False)
    import torch
    worker_threads = os.environ.get('EMBER_WORKER_CPU_THREADS')
    if worker_threads:
        torch.set_num_threads(int(worker_threads))
    service_threads = torch.get_num_threads()
    import torch.distributed as dist
    from ember.graphs.graph_manager import GraphManager
    from ember.cache.kv_cache import CacheGeometry, PagedKVStore
    from ember.graphs.persistence import prepare_foundry

    if lora is not None and not deferred:
        from ember.weights.lora import prefetch
        pending_adapter = prefetch(lora)
    lifecycle = Lifecycle()
    capture_observations = {"calls": 0}
    original_capture_begin = torch.cuda.CUDAGraph.capture_begin
    def observed_capture_begin(graph, *args, **kwargs):
        capture_observations["calls"] += 1
        if config.mode == "load":
            raise RuntimeError("CUDA capture is forbidden in the native LOAD lifecycle")
        return original_capture_begin(graph, *args, **kwargs)
    torch.cuda.CUDAGraph.capture_begin = observed_capture_begin
    stages = {'startup_plan': asdict(startup)}
    started = time.perf_counter()
    if image_layout and primary is None:
        image = open_image()
        if image is not None:
            stages['image_read'] = time.perf_counter() - started
    elif primary is not None:
        stages.update(image_read=image_time, native_submission=submitted, native_bootstrap=True)
    operators = init = None
    if bind_comm or bind_ops:
        init = image.program.get('startup')
        if not init or init['version'] != 1:
            raise ValueError('missing image startup plan; create a new SAVE')
        if bind_comm and not (init.get('decode') and init.get('prefill')):
            raise ValueError('execution image has no packed communication plan')
        if bind_ops:
            from ember.execution.image_startup import Operators
            operators = Operators(Path(rank_archive), init)
            cleanup.callback(operators.close)
        stages['image_startup'] = dict(communication=bind_comm, operators=bind_ops)
    if (not use_image and not startup.preload_host and early_cuda is not None
            and os.environ.get('EMBER_MODEL_META_PREWARM', '1') == '1'):
        prewarm_started = time.perf_counter()
        with torch.device('meta'):
            torch.nn.Linear(4, 4)
            torch.nn.Embedding(4, 4)
        stages['model_meta_prewarm'] = time.perf_counter() - prewarm_started
    layout = group_plan.layout
    communication = group_plan.communication
    bucket, capacity = communication.bucket, communication.rows
    dtype = getattr(torch, config.dtype)

    def declare(group, topology=None):
        from ember.models.adapter import model_adapter
        adapter = model_adapter(config, identity["model"], group_plan)
        stages['adapter_ready'] = time.perf_counter() - started
        slots = adapter.config.num_experts_per_tok if group_plan.experts.logical_partitions else 0
        return adapter, communication.bind(group, adapter.config.hidden_size, dtype, topology,
                                           layout=layout,route_slots=slots)

    meta_model = None
    if image is not None:
        global_config = image.config
        collective = communication.bind(None, global_config.hidden_size, dtype, (rank, config.world_size))
    elif startup.early_meta:
        begin = time.perf_counter()
        adapter, collective = declare(None, (rank, config.world_size))
        meta_model = adapter.create_meta_model(collective, dtype)
        stages['early_model_meta'] = time.perf_counter() - begin
    if startup.preload_host:
        # Host modules only. Keep CUDA bindings after device selection and
        # FlashInfer imports after exact CuTe selects its package layout.
        begin = time.perf_counter()
        # Symmetric memory's first contiguous-stride check also needs this on image LOAD.
        import torch.fx.experimental.symbolic_shapes
        import cutlass
        import tvm_ffi
        import jinja2
        stages['aot_host_imports'] = time.perf_counter() - begin
    if startup.early_backend:
        from ember.models.exact_cute_norm import preload_tp_backend
        begin = time.perf_counter()
        preload_tp_backend(communication=startup.overlap_comm)
        stages['backend_imports'] = time.perf_counter() - begin
        stages['torch_cuda_before_device'] = torch.cuda.is_initialized()
    if incoming is not None and not resident:
        incoming.admit()
    prepared_reader = None
    if restore != 'model':
        import ctypes
        if not hasattr(ctypes.CDLL(startup.native_library), 'ember_transfer_planned'):
            restore, reason = 'model', 'native transfer library has no plan support'
    if image is not None and restore != 'root':
        raise ValueError('execution image requires root transfer: ' + reason)
    stages['weight_restore'] = dict(mode=restore, reason=reason)
    if restore != 'model' and incoming is None:
        from ember.weights.weight_index import IndexedWeights
        from ember.weights.weight_transfer import SLOT_BYTES
        begin = time.perf_counter()
        snapshot.verify()
        saved = snapshot.record['execution_resources']['contracts']['weight_layout']
        if not deferred:
            prepared_reader = IndexedWeights(Path(rank_archive), config.model, None, rank, config.world_size,
                                             group_plan.weight_indices[rank], group_plan.weight_transfers[rank])
            cleanup.callback(prepared_reader.close)
            prepared_reader.prepare_host(SLOT_BYTES, saved['views'])
        if restore in ('layout', 'root'):
            from ember.weights.weight_layout import WeightLayout
            saved_layout = WeightLayout.restore(saved, snapshot.record['resources'])
        stages['weight_host_prepare'] = time.perf_counter() - begin
    if prepare_key:
        waiting = time.perf_counter()
        stages['triton_key'] = key.result()
        stages['triton_key_wait'] = time.perf_counter() - waiting
    if early_cuda is not None:
        thread, state = early_cuda
        if startup.read_files and thread.is_alive() and os.environ.get('EMBER_EARLY_WEIGHT_GC', '1') != '0':
            # Reclaim import cycles while the CUDA context is still in flight.
            # Keep automatic GC enabled throughout binding and serving.
            import gc
            if gc.isenabled():
                begin = time.perf_counter()
                gc.collect(2)
                stages['weight_gc'] = time.perf_counter() - begin
        waiting = time.perf_counter()
        thread.join()
        stages['early_cuda_wait'] = time.perf_counter() - waiting
        if state.get('error') is not None:
            raise state['error']
        stages['early_cuda_init'] = 0.0 if resident else state['finished'] - state['started']
        stages['primary_started_monotonic'] = state['started']
        stages['primary_ready_monotonic'] = state['finished']
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    stages['device_monotonic'] = time.perf_counter()
    stages['device_ready'] = stages['device_monotonic'] - started
    if not resident:
        dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                                world_size=config.world_size, timeout=timedelta(seconds=config.timeout))
    group = dist.group.WORLD
    stages['process_group_ready'] = time.perf_counter() - started
    if config.uses_init_plan:
        from ember.graphs.restore_init import configure_runtime
        configure_runtime()
    stages["runtime"] = prepare_foundry(config.mode, rank_archive, config.base_addr, config.region_size,
                                        snapshot=snapshot)
    stages['foundry_ready'] = time.perf_counter() - started
    if snapshot is not None:
        stages['archive_verified_monotonic'] = snapshot.verified_at
    if meta_model is None and image is None:
        adapter, collective = declare(group)
    else:
        collective.bind_group(group)
    if image is None:
        global_config = adapter.config
    stages['collective_constructed'] = time.perf_counter() - started
    delayed_weights = config.uses_init_plan or config.overlap_weight_loading
    weight_threads = os.environ.get('EMBER_WEIGHT_CPU_THREADS') if config.mode == 'load' else None
    packed_weights = config.uses_init_plan and os.environ.get('EMBER_PACKED_WEIGHTS') == '1'
    early_weights = startup.on_storage
    native_weights = startup.native_library
    weight_index = None
    def weight_shards(model):
        nonlocal weight_index
        if prepared_reader is not None:
            if saved_layout is None:
                prepared_reader.model = model
            return prepared_reader
        if startup.artifacts.weight_index:
            from ember.weights.weight_index import IndexedWeights, WeightIndex
            if config.mode == 'save':
                weight_index = WeightIndex(model, config.model, rank, config.world_size)
            elif native_weights:
                return IndexedWeights(Path(rank_archive), config.model, model, rank,
                                      config.world_size, group_plan.weight_indices[rank],
                                      group_plan.weight_transfers[rank] if group_plan.weight_transfers else None)
        if packed_weights and config.mode == 'load':
            from ember.weights.packed_weights import read_rank_weights
            return read_rank_weights(rank_archive, config.model, model, rank, config.world_size)
        return adapter.weight_shards(model, collective, weight_index)
    startup_weights = incoming
    def start_weights(model):
        nonlocal startup_weights
        from ember.weights.weight_pipeline import WeightPipeline
        from ember.resources.resource_runtime import workspace_scope
        if weight_threads:
            torch.set_num_threads(int(weight_threads))
        startup_weights = WeightPipeline(model, weight_shards(model), scope=workspace_scope(),
                                         native_library=native_weights, replica_group=replica_group,
                                         read_files=startup.read_files, weight_layout=saved_layout)
        cleanup.callback(startup_weights.close)
        startup_weights.start()
        if startup.transfer:
            startup_weights.start_transfer(rank)
        if startup.preload_host and startup.artifacts.moe_aot:
            from ember.execution.moe_aot import prepare_moe_modules
            begin = time.perf_counter()
            prepare_moe_modules()
            stages['moe_host_imports'] = time.perf_counter() - begin
    if startup.read_files:
        import gc
        collections = gc.get_stats()[2]['collections']
    if saved_layout is not None:
        from ember.resources.resource_runtime import workspace_scope
        saved_layout.allocate(workspace_scope(), 'cuda', deferred=deferred, incoming=incoming)
        cleanup.callback(saved_layout.close)
        if restore == 'root' and not deferred and incoming is None:
            start_weights(None)
    callback = start_weights if early_weights and restore != 'root' else None
    if image is not None:
        if portable:
            from ember.execution.split_image import SplitImage
            model = SplitImage(image,saved_layout,collective)
            stages['image_bound_monotonic'] = time.perf_counter()
        else:
            from ember.execution.image_ops import BoundImage
            model = BoundImage(image, saved_layout, operators)
        stages['execution_image'] = model.report()
    else:
        model = adapter.create_model(collective, dtype, deferred=delayed_weights, meta_model=meta_model,
                                     on_storage=callback, weight_layout=saved_layout, image_layout=image_layout)
    if config.w8a8:
        from ember.models.weight_only import bind_w8a8
        stages['w8a8'] = bind_w8a8(model)
    if prefill_aot and model.prepared_norm.contract.get('binding') != 'direct-installed-cute-functions-v1':
        raise ValueError('prefill AOT requires the qualified exact CuTe norm backend')
    if flashinfer_aot:
        from ember.execution.flashinfer_aot import stage_libraries, verify_libraries
        if config.mode == 'load':
            begin = time.perf_counter()
            stages['flashinfer_aot'] = stage_libraries(Path(rank_archive), saving=False)
            stages['flashinfer_stage_seconds'] = time.perf_counter() - begin
    if startup.read_files:
        stages['model_full_collections'] = gc.get_stats()[2]['collections'] - collections
    if config.weight_packing and config.mode == 'load':
        wl = model.weight_layout
        stages['weight_views_begin_monotonic'] = wl.views_begin
        stages['weight_views_end_monotonic'] = wl.views_end
        stages['weight_root_monotonic'] = (incoming.metrics['mapped_monotonic'] if incoming else wl.root_ready)
        if hasattr(wl, 'cursors'):
            stages['weight_cursors'] = wl.cursors
    if audit:
        imports['model'] = import_snapshot()
    stages['model_created'] = time.perf_counter() - started
    if startup.overlap_comm and not startup.early_backend:
        pool = ThreadPoolExecutor(1, thread_name_prefix='ember-bind')
        backend = pool.submit(_prepare_backend_imports, rank)
        pool.shutdown(wait=False)
    if hasattr(model, 'startup_breakdown'):
        stages['model_build_breakdown'] = model.startup_breakdown
    if deferred:
        stages['weights_deferred'] = True
    elif early_weights:
        stages['weight_on_storage'] = True
    elif config.overlap_weight_loading:
        start_weights(model)
    elif weight_threads:
        torch.set_num_threads(int(weight_threads))
    geometry = CacheGeometry(global_config.num_hidden_layers, config.num_blocks, config.block_size,
                             model.config.num_key_value_heads, global_config.head_dim)
    from ember.resources.workspace_plan import plan_attention
    from ember.cache.capacity_plan import plan_kv_capacity
    from ember.cache.kv_cache import kv_resource_specs
    attention_policy, workspace_plan = plan_attention(config, model.config, saved=saved_attention,
        capability=torch.cuda.get_device_capability(), torch_version=torch.__version__,
        workspace=image.workspace if image is not None else None)
    kv_type = 'float8_e4m3fn' if config.kv_dtype=='fp8' else config.dtype
    latent = (model.config.latent_layout(geometry.blocks,geometry.block_size,kv_type)
              if hasattr(model.config,'latent_layout') else None)
    if config.kv_dtype=='fp8':
        if not attention_policy.tensor_core or torch.cuda.get_device_capability() < (8,9):
            raise ValueError('FP8 KV requires tensor core paged attention and E4M3 support')
        stages['kv_storage'] = dict(dtype=kv_type, scale=1., query=config.dtype)
    if image_layout and not portable and not attention_policy.tensor_core:
        raise ValueError('execution image requires fused paged tensor-core decode')
    if image is not None:
        if config.memory_isolation == 'attention':
            attention_policy = replace(attention_policy, shared_float=False)
        kv_capacity = image.kv_capacity
        geometry = replace(geometry, blocks=kv_capacity.blocks)
    else:
        if config.memory_isolation == 'attention':
            from ember.resources.resource_plan import compile_plan
            if not attention_policy.shared_float:
                raise ValueError('attention isolation requires qualified shared scratch')
            workspace_plan = compile_plan(workspace_plan.resources, workspace_plan.operations)
            attention_policy = replace(attention_policy, shared_float=False)
        kv_specs = latent.resources() if latent else kv_resource_specs(geometry,kv_type)
        kv_capacity = plan_kv_capacity(workspace_plan, kv_specs,
            base_blocks=config.num_blocks, max_batch=config.max_batch, max_context=config.max_context,
            block_size=config.block_size, automatic=config.auto_kv_capacity,
            virtual_capacity=bool(config.device_memory_budget_mib))
        geometry = replace(geometry, blocks=kv_capacity.blocks)
        if config.shared_blas_workspace:
            from ember.resources.blas_workspace import compute_workspace_plan
            workspace_plan = compute_workspace_plan(workspace_plan, isolation=config.memory_isolation)
    store, options = PagedKVStore, {}
    if 'ember_windows_v1' in identity['model']:
        from ember.cache.layer_attention import WindowedKVStore
        if config.reclaim_windows:
            from ember.cache.window_memory import ReclaimingKVStore
            store = ReclaimingKVStore
            if snapshot is not None:
                options['saved'] = snapshot.record['execution_resources']['contracts']['kv_residency']
        else:
            store = WindowedKVStore
        options['windows'] = tuple(identity['model']['ember_windows_v1'])
    if latent:
        from ember.cache.latent import LatentKVStore
        latent = replace(latent,blocks=geometry.blocks)
        geometry = latent.geometry
        cache = LatentKVStore(latent,device='cuda',elastic=config.elastic_kv,
                              foundry=config.mode in ('save','load'))
        if config.elastic_kv and config.mla_fusion:
            model.model.mla_slots = cache.virtual.plan.write_slots
        stages['mla'] = latent.contract()
        if config.mla_fusion:
            stages['mla_prepare'] = 'shared-angles-fused-write-v1'
    else:
        cache = store(geometry, device="cuda", dtype=dtype, kv_dtype=getattr(torch,kv_type),
                      elastic=config.elastic_kv, foundry=config.mode in ('save','load'), **options)
    if cache.groups:
        stages['attention_groups'] = list(cache.groups)
    scratch = None
    saved_scratch = image.contracts.get('resident_scratch') if image is not None else None
    if saved_scratch is not None or (config.mode == 'save' and os.environ.get('EMBER_RESIDENT_SCRATCH') == '1'):
        if not (image_layout and config.prefill_graphs and config.elastic_kv and
                (saved_scratch is not None or model.weight_layout.mapping is not None)):
            raise ValueError('reclaimable scratch requires a resident image with elastic KV and prefill graphs')
        from ember.resources.resident_scratch import ResidentScratch
        prime_bytes = (128 * model.config.hidden_size * dtype.itemsize
                       if deferred and startup.prime_prefill and not config.memory_isolation else 0)
        scratch = ResidentScratch(workspace_plan, saved_scratch, prime_bytes=prime_bytes)
        cleanup.callback(scratch.close)
    activation_arena = None
    step_resources = None
    if config.activation_arena or config.operator_resources:
        from ember.resources.activation_arena import ActivationArena
        from ember.resources.resource_runtime import workspace_scope
        if image is not None:
            activation_arena = ActivationArena.from_image(image.arena, image.activation_plan,
                                                          workspace_scope(), cache.key.view(dtype), scratch=scratch)
            model.bind(collective, activation_arena.tensors)
            stages['image_bound_monotonic'] = time.perf_counter()
        else:
            activation_arena = ActivationArena(model,capacity,workspace_scope(),
                                               share=config.memory_isolation != 'activations',
                                               operator_resources=config.operator_resources, scratch=scratch)
        from ember.resources.step_resources import StepResources
        step_resources = StepResources(bucket,capacity,config.max_context,config.block_size,
                                        workspace_scope(),adapter_slots=bool(config.lora_graph))
    lifecycle.advance("resources_ready")
    storage_stage = "model_storage_and_kv_ready" if delayed_weights else "weights_and_kv_ready"
    stages[storage_stage] = time.perf_counter() - started
    collective.prepare(saved=init['decode'] if bind_comm else None, record=record_comm)
    if startup.overlap_comm and not startup.early_backend:
        waiting = time.perf_counter()
        stages['backend_imports'] = backend.result()
        stages['backend_import_wait'] = time.perf_counter() - waiting
    stages['collective_prepare'] = collective.prepare_seconds
    if config.decode_reduce_norm:
        begin = time.perf_counter()
        from .reduce_norm import ReduceNorm
        collective.reduce_norm = ReduceNorm(group, bucket, global_config.hidden_size)
        stages['reduce_norm'] = time.perf_counter() - begin
    lifecycle.advance("communication_ready")
    stages['communication_monotonic'] = time.perf_counter()
    stages['communication_ready'] = stages['communication_monotonic'] - started
    compatibility = {
        # TorchVersion is a str subclass. Pickling it imports torch in an
        # otherwise CPU-only coordinator while it receives the Ready packet.
        **identity, "rank": rank, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
        "collective": collective.algorithm, "kv_geometry": asdict(geometry),
        "kv_capacity": kv_capacity.description(),
    }
    mla_bundle = (config.mla_fusion and config.decode_fastpath and
                  (config.mode=='save' or (snapshot and 'mla_bundle' in snapshot.record['compatibility'])))
    if mla_bundle:
        compatibility['mla_bundle'] = 'rotary-candidate-select-v1'
    if config.attention == "flashinfer":
        import importlib.metadata
        compatibility["flashinfer"] = importlib.metadata.version("flashinfer-python")
        if config.fa3_fence:
            from pathlib import Path as LibraryPath
            from flashinfer.jit import env as jit_env
            fixed_fa3=LibraryPath(config.fa3_fence).resolve()
            if (compatibility["flashinfer"]!='0.7.4' or tuple(compatibility['capability'])!=(9,0)
                    or fixed_fa3.stem!=fixed_fa3.parent.name):
                raise ValueError('incompatible private FA3 AOT library')
            jit_env.FLASHINFER_AOT_DIR=fixed_fa3.parent.parent
    stages['compatibility_ready'] = time.perf_counter() - started
    from ember.execution.execution_plan import DecodeExecutionPlan
    from ember.execution.execution_backend import bind_initialization
    input_staging = group_plan.input_staging
    execution = DecodeExecutionPlan(model, cache, max_context=config.max_context,
        attention_backend=config.attention, input_staging=input_staging,
        native_decode=config.decode_fusion, resource_providers=(collective,),
        workspace_prefill=bool(config.prefill_chunk_size), workspace_config=config,
        workspace_plan=workspace_plan, attention_policy=attention_policy,
        activation_arena=activation_arena, step_resources=step_resources,
        reuse_attention_plan=layout.attention_dp > 1 and os.environ.get('EMBER_EP_PLAN_REUSE', '0') == '1')
    stages['execution_ready'] = time.perf_counter() - started
    graphs = GraphManager(model, cache,
                            max_batch=layout.decode_rows, decode_plan=config.decode_plan,
                            max_context=config.max_context,
                            mode=config.mode, archive=rank_archive, attention_backend=config.attention,
                            profile=False, input_staging=input_staging,
                            native_decode=config.decode_fusion, execution=execution,
                            init_plan=bind_initialization(config, cache, collective, prefill_init=prefill_init_plan))
    if config.lora_graph:
        from ember.weights.graph_lora import GraphFactors
        graphs.lora_graph = GraphFactors(model,config,rank,step_resources)
        execution.resource_providers += (graphs.lora_graph,)
    if config.score_graph:
        from ember.execution.score_buffer import ScoreBuffer
        graphs.score_buffer = ScoreBuffer(model,max(graphs.entries))
        execution.resource_providers += (graphs.score_buffer,)
        stages['score_buffer'] = graphs.score_buffer.report()
    graphs.defer_weights = deferred
    graphs.archive_snapshot = snapshot
    graphs.capture_stream = collective.stream
    stages['decode_buckets'] = list(graphs.entries)
    stages['graph_manager_ready'] = time.perf_counter() - started
    if startup.preload_host:
        import sys
        stages['dynamo_loaded'] = 'torch._dynamo' in sys.modules
    if config.shared_blas_workspace:
        from ember.resources.blas_workspace import BlasWorkspace
        execution.blas_workspace = BlasWorkspace(execution.workspace('blas.float'),collective.stream)
        execution.resource_providers += (execution.blas_workspace,)
    dist.barrier(group)
    stages['pregraph_barrier_ready'] = time.perf_counter() - started
    weights = None
    if config.uses_init_plan and not deferred:
        weights = startup_weights
        if weights is None:
            from ember.weights.weight_pipeline import WeightPipeline
            from ember.resources.resource_runtime import workspace_scope
            weights = WeightPipeline(model, weight_shards(model),scope=workspace_scope())
    if startup_weights is not None and not config.uses_init_plan:
        startup_weights.consume()
        stages['weight_data_ready'] = time.perf_counter() - started
        stages['weight_pipeline'] = dict(startup_weights.metrics)
    def create_prefill():
        from ember.execution.execution_plan import PrefillExecutionPlan
        prefill_workspace = (execution.workspace('prefill.float')
                             if config.prefill_chunk_size and config.attention == 'flashinfer' else None)
        overlap = None
        if config.prefill_decode_overlap:
            from ember.execution.prefill_overlap import PrefillOverlap
            overlap = PrefillOverlap(model, collective, activation_arena, config, bucket, capacity,
                                     saved=init['prefill'] if bind_comm else None, record=record_comm)
            stages['prefill_collective_prepare'] = overlap.collective.prepare_seconds
            stages['prefill_peer_monotonic'] = time.perf_counter()
        prefill_model = model.private_prefill(overlap) if image is not None and overlap is not None else model
        prefill = PrefillExecutionPlan(prefill_model, cache, overlap.stream if overlap else collective.stream, config, rank,
                                      workspace=overlap.workspace if overlap else prefill_workspace,
                                      step_resources=overlap.step if overlap else step_resources,
                                      collective=overlap.collective if overlap else collective)
        if overlap is not None:
            prefill.output_scope = overlap.execution_scope
        return prefill,overlap,prefill_workspace

    prefill = None
    if startup.artifacts.serial_shapes:
        from ember.graphs.serial_prefill import SerialPrefillGraphs
        prefill,overlap,prefill_workspace = create_prefill()
        prefill.graphs = SerialPrefillGraphs(prefill,prefill_workspace,startup.artifacts.serial_shapes,
                                             graphs.graph_memory.pool)
        stages['prefill_plan_source'] = 'serial-archive' if snapshot else 'serial-schedule'
        stages['prefill_plan_calls'] = len(prefill.graphs.entries)
    elif config.prefill_graphs:
        from ember.graphs.prefill_graphs import PrefillGraphs
        prefill,overlap,prefill_workspace = create_prefill()
        stages['prefill_plan_monotonic'] = time.perf_counter()
        saved_layouts = None
        if (snapshot is not None and prefill_init_plan and not config.mixed_backbone
                and (image is not None or os.environ.get('EMBER_SAVED_PREFILL_PLANS') == '1')):
            contract = snapshot.record['execution_resources']['contracts']['prefill_graphs']
            if contract['version'] != 1 or contract['slots'] != 2:
                raise ValueError('unsupported prefill graph contract')
            saved_layouts = contract['plan_layouts']
        prefill.graphs = PrefillGraphs(prefill, overlap, config.mode, saved_layouts=saved_layouts)
        stages['prefill_plan_source'] = 'archive' if saved_layouts is not None else 'online'
        stages['prefill_plan_calls'] = sum(e.attention.plan_calls for e in prefill.graphs.entries
                                          if not e.mixed)
    if prefill is not None:
        graphs.prefill_graphs = prefill.graphs
        execution.resource_providers += (prefill.graphs,)
    stages['prefill_bound_monotonic'] = time.perf_counter()
    stages['prefill_graphs_ready'] = stages['prefill_bound_monotonic'] - started
    def warm_prefill_startup(*, before_capture=False):
        from ember.scheduling.scheduler import ChunkPlan
        saved_graphs = prefill.graphs
        if before_capture:
            prefill.graphs = None  # The eager diagnostic runs before these graphs are captured.
        try:
            count = min(2, config.block_size, config.prefill_chunk_size)
            prefill(ChunkPlan("warmup", 0, (1,) * count, tuple(range(count)), (), True), (0,))
            if config.device_memory_budget_mib:
                warm_chunks,warm_tables,next_page = [],[],0
                for i in range(config.max_batch):
                    count = min(config.max_context,capacity//config.max_batch+(i<capacity%config.max_batch))
                    pages = tuple(range(next_page,next_page+(count+config.block_size-1)//config.block_size))
                    slots = tuple(range(next_page*config.block_size,next_page*config.block_size+count))
                    warm_chunks.append(ChunkPlan(str(i),0,(1,)*count,slots,(),True))
                    warm_tables.append(pages);next_page += len(pages)
                with torch.cuda.stream(collective.stream), cache.virtual.diagnostic_blocks(range(next_page)):
                    prefill.batch(warm_chunks,warm_tables)
            collective.stream.synchronize()
        finally:
            prefill.graphs = saved_graphs
    if prefill_init_plan and config.mode == 'save':
        graphs.prefill_startup_warmup = lambda: warm_prefill_startup(before_capture=True)
    if startup.prime_prefill:
        from ember.execution.prefill_prime import prime_prefill
        # No graph is launched between restore submission and handover.
        # Reserve the BLAS prefix for the prime GEMM on the same worker stream.
        if config.shared_blas_workspace:
            from ember.resources.blas_workspace import BLAS_BYTES
            prefill_workspace = prefill_workspace[BLAS_BYTES:]
        # Small plans may need a new CUDA allocator segment for the first
        # eager op. Wait until the recorded allocation region is closed.
        graphs.prime_after_restore = not attention_policy.prime_during_build
        def prime():
            if bind_ops:
                begin = time.perf_counter()
                stages['image_kernels'] = operators.bind(model, cache, collective)
                stages['image_kernel_bind'] = time.perf_counter() - begin
            prime_prefill(model, cache, collective.stream, prefill_workspace)
        graphs.prime_eager = prime
    elif bind_ops:
        stages['image_kernels'] = operators.bind(model, cache, collective)
    if audit:
        imports['before_materialize'] = import_snapshot()
    stages['before_materialize'] = time.perf_counter() - started
    graphs.materialize(compatibility, weight_pipeline=weights)
    # Transfer drained. The model now owns the root until graph teardown.
    cleanup.pop_all()
    if config.mode=='load' and not cache.groups and os.environ.get('EMBER_DECODE_LIVE_KV')=='1':
        from ember.execution.live_kv import bind_live_kv
        execution.live_kv = bind_live_kv(execution, graphs.entries)
    stages['live_kv_buckets'] = list(execution.live_kv)
    if config.guard_decode_cost:
        stages['live_kv_slots'] = {b:plan.layout[0] for b,plan in execution.live_kv.items()}
    stages['materialized_monotonic'] = time.perf_counter()
    if mla_bundle:
        from ember.execution.mla_startup import archive_or_bind
        stage = time.perf_counter()
        operators,stages['mla_bundle'] = archive_or_bind(Path(rank_archive),model,cache,collective,
                                                         saving=config.mode=='save')
        stages['mla_bundle_seconds'] = time.perf_counter()-stage
    if startup.artifacts.standalone_norm:
        from ember.models.exact_cute_norm import prefill_norm_artifacts
        stage = time.perf_counter()
        prefill_norm_artifacts(model,Path(rank_archive),saving=config.mode=='save',
                               rms_only=True,all_hidden=True)
        stages['standalone_norm'] = dict(width=model.config.hidden_size,seconds=time.perf_counter()-stage)
    if prefill_aot:
        from ember.models.exact_cute_norm import prefill_norm_artifacts
        stage = time.perf_counter()
        prefill_norm_artifacts(model, Path(rank_archive), saving=config.mode == 'save')
        stages['prefill_aot'] = time.perf_counter() - stage
    if flashinfer_aot:
        if config.mode == 'save':
            stages['flashinfer_aot'] = stage_libraries(Path(rank_archive), saving=True)
        else:
            verify_libraries(stages['flashinfer_aot'])
    if config.fa3_fence:
        if str(fixed_fa3) not in LibraryPath('/proc/self/maps').read_text():
            raise RuntimeError('FA3 private module was not bound')
        stages['fa3_fence']=str(fixed_fa3)
    if config.mixed_backbone in ('buckets-v1','buckets-v2'):
        from ember.execution.mixed_buckets import bind_rows
        prefill.graphs.compatible_rows=bind_rows(prefill,config.mode,group,stages)
        if os.environ.get('EMBER_MIXED_HIDDEN_AUDIT')=='1':
            prefill.graphs.replay=prefill.graphs.audit_replay
        if os.environ.get('EMBER_ABLATE_PREFILL_2048_16')=='1':
            # Keep both restored slots, planner and page tables. Only the
            # execution decision switches to the identical eager model call.
            for entry in prefill.graphs.by_shape[(2048,16)]:
                entry.attention.graph_entry=None
    if weight_threads:
        torch.set_num_threads(service_threads)
    if weight_index is not None:
        stages['weight_index'] = weight_index.write(Path(rank_archive))
        if saving_image:
            from ember.execution.image import compile_image
            if record_init:
                from ember.execution.image_startup import compile_startup
                begin = time.perf_counter()
                init = compile_startup(Path(rank_archive), model, cache, collective, overlap.collective)
                stages['image_compile_startup'] = time.perf_counter() - begin
            stages['execution_image'] = compile_image(Path(rank_archive), model, activation_arena,
                                                      group_plan, stages['weight_index'], rank, startup=init)
    if packed_weights and config.mode == 'save':
        from ember.weights.packed_weights import write_rank_weights
        stage = time.perf_counter()
        stages['packed_weights'] = write_rank_weights(rank_archive, config.model, model,
            adapter.weight_shards(model, collective), rank, config.world_size)
        stages['packed_weights']['seconds'] = time.perf_counter() - stage
    if config.decode_reduce_norm:
        collective.reset_for_restore()
    if config.uses_init_plan and not deferred:
        stages['weight_data_ready'] = time.perf_counter() - started
        stages['weight_pipeline'] = dict(weights.metrics)
    if prefill is None:
        prefill,overlap,prefill_workspace = create_prefill()
    if prefill_init_plan and config.mode == 'load':
        # InitPlan restores driver allocations, not the FlashInfer wrapper's
        # current-process backend selection required by WorkerPreparation.
        stage = time.perf_counter()
        count = min(2, config.block_size, config.prefill_chunk_size)
        prefill.attention.plan(past_slots=(), write_slots=tuple(range(count)), blocks=(0,),
            page_size=config.block_size, num_qo_heads=model.config.num_attention_heads,
            num_kv_heads=model.config.num_key_value_heads, head_dim=model.config.head_dim,
            dtype=cache.key.dtype)
        stages['prefill_plan_bind'] = time.perf_counter() - stage

    if config.schedule.local_prefill and not (getattr(model, 'ep_vocab_shard', False)
                                     and hasattr(model, 'ep_execution_contract')):
        raise ValueError('EP prefill DP needs EMBER_EP_EXECUTION_FUSION=1 and EMBER_EP_VOCAB_SHARD=1')
    def bind_expert_objects():
        from ember.execution.moe_aot import moe_artifacts
        stage = time.perf_counter()
        stages['moe_objects'] = moe_artifacts(Path(rank_archive), saving=config.mode == 'save')
        stages['moe_bind_seconds'] = time.perf_counter() - stage

    # Eager expert prefill is outside the decode capture pool. Export after
    # the SAVE warmup and bind before the real LOAD warmup on the live stream.
    if startup.artifacts.moe_aot and config.mode == 'load':
        bind_expert_objects()
    def bind_ep_prefill():
        from ember.execution.moe_aot import ep_prefill_artifacts
        stage = time.perf_counter()
        stages['ep_prefill_aot'] = ep_prefill_artifacts(Path(rank_archive), model,
                                                        saving=config.mode == 'save')
        stages['ep_prefill_bind_seconds'] = time.perf_counter() - stage

    if ep_prefill_aot and config.mode == 'load':
        bind_ep_prefill()
    if config.prefill_chunk_size and not prefill_init_plan:
        stage = time.perf_counter()
        warm_prefill_startup()
        stages['prefill_warmup_seconds'] = time.perf_counter() - stage
    if startup.artifacts.moe_aot and config.mode == 'save':
        bind_expert_objects()
    if ep_prefill_aot:
        if config.mode == 'save':
            bind_ep_prefill()
        else:
            from ember.execution.flashinfer_aot import verify_libraries
            verify_libraries(stages['ep_prefill_aot'], operator='moe_utils')
    stages['prefill_warmup_forward_calls'] = (0 if prefill_init_plan and config.mode == 'load'
                                              else int(bool(config.prefill_chunk_size))
                                              + int(bool(config.device_memory_budget_mib)))
    preparation = None
    if config.worker_prepare_overlap:
        from .worker_preparation import WorkerPreparation
        preparation = WorkerPreparation(prefill, graphs)
    if scratch and use_image and not config.shared_blas_workspace:
        # The first eager prefill GEMM would otherwise claim its private BLAS
        # workspace after the KV budget had already been published.
        before = torch.cuda.memory_allocated()
        with torch.cuda.stream(overlap.stream):
            torch.cuda.current_blas_handle()
        stages['private_blas_bytes'] = torch.cuda.memory_allocated() - before
    stages["prefill_ready"] = time.perf_counter() - started
    torch.cuda.synchronize()
    # A prepared resident image has no mapped weights until activation.
    if lora is not None and not deferred:
        from ember.weights.lora import activate
        stages['lora'] = activate(model, config, rank, lora, prepared=pending_adapter)
        del pending_adapter
    def bind_adapters(plans, stats):
        if graphs.lora_graph is not None:
            graphs.lora_graph.reset()
            stats['lora_graph'] = graphs.lora_graph.report()
        if plans:
            from ember.weights.batched_lora import AdapterBank
            active = AdapterBank(model,config,rank,plans,graph=graphs.lora_graph)
            torch.cuda.current_stream().synchronize()
            stats['adapters'] = active.report()
            return active

    dist.barrier(group)
    if not deferred:
        bank = bind_adapters(adapters,stages)
        execution.resources.publish_ready()
    lifecycle.advance("graphs_ready")
    if config.mode == "load" and graphs.capture_calls:
        raise RuntimeError("LOAD must never capture or fall back")
    from ember.execution.capabilities import optimization_report
    stages['optimizations'] = optimization_report(config, startup, attention_policy, collective,
                                                  stages, graphs)
    stages["graphs_ready_monotonic"] = time.perf_counter()
    stages["graphs_ready"] = stages["graphs_ready_monotonic"] - started
    binding = None
    if resident and saved_layout.mapping is not None:
        from .resident_worker import ResidentBinding
        binding = ResidentBinding(rank, config, group_plan, rank_archive, saved_layout, cache, graphs,
                                  collective, overlap)
    receipt = {"rank": rank, "state": lifecycle.state, "capture_calls": graphs.capture_calls,
                     "attention_profile": attention_policy.name, "budget_snapshot": None,
                     "cuda_capture_calls": capture_observations["calls"],
                     "stages": stages, "graph_materialize": graphs.materialize_seconds,
                     "collective": collective.algorithm, "compatibility": compatibility,
                     "pointers": collective.pointers(), "kv_capacity": kv_capacity.description(),
                     "resource_memory": execution.memory_report(),
                     "kv_residency": cache.virtual.plan.description() if cache.virtual is not None else None,
                     "activation_arena": activation_arena.report() if activation_arena is not None else None}
    if primary is not None and config.worker_cpu_affinity:
        receipt['gpu_node'] = primary.numa_node()
    while True:
        if deferred:
            lifecycle.prepare_image()
            request = binding.park(connection, prepared=dict(
                graph_materialize=graphs.materialize_seconds, seconds=stages['graphs_ready'],
                capture_calls=capture_observations['calls'], prefill_calls=stages['prefill_warmup_forward_calls'],
                private_blas_bytes=stages.get('private_blas_bytes', 0),
                scratch_mapped_bytes=scratch.mapping.report()['resident_bytes'] if scratch else 0,
                weight_pipeline=stages.get('weight_pipeline')))
        else:
            if config.device_memory_budget_mib:
                free, total = torch.cuda.mem_get_info()
                receipt['budget_snapshot'] = dict(total_bytes=total, device_used_bytes=total-free,
                                                   kv_resident_bytes=cache.virtual.report()['resident_bytes'])
            if audit:
                receipt['stages']['imports'] = dict(imports, ready=import_snapshot())
            if binding is not None:
                receipt['resident'] = binding.receipt()
            connection.send(receipt)
            action = _serve(connection, rank, config, lifecycle, group, layout, collective, cache, model,
                            graphs, execution, prefill, overlap, preparation, geometry, bucket, capture_observations, bank)
            del bank
            if action == 'close':
                break
            if binding is None:
                raise RuntimeError('this archive cannot be parked')
            request = binding.park(connection)
        if request.get('op') == 'close':
            break
        # Native transfer takes its reader width from torch.get_num_threads().
        # Match first LOAD before starting H2D and restore the serving width.
        if weight_threads:
            torch.set_num_threads(int(weight_threads))
        if request.get('lora') is not None:
            from ember.weights.lora import prefetch
            pending_adapter = prefetch(request['lora'])
        adapters = request.get('adapters')
        timing = binding.reload(request, native_weights, primary=primary)
        if audit:
            imports = dict(reloaded=import_snapshot())
        # Reload has replaced all pages, including any previously merged projections.
        if getattr(model, '_active_lora', None) is not None:
            model._active_lora = None
        if request.get('lora') is not None:
            from ember.weights.lora import activate
            timing['lora'] = activate(model, config, rank, request['lora'], prepared=pending_adapter)
            del pending_adapter
        if weight_threads:
            torch.set_num_threads(service_threads)
        bank = bind_adapters(adapters,timing)
        if deferred:
            execution.resources.publish_ready()
            stages['weight_pipeline'] = timing['weight_pipeline']
            stages['optimizations'] = optimization_report(config, startup, attention_policy, collective,
                                                          stages, graphs)
            deferred = False
        lifecycle.reactivate()
        receipt['stages'] = dict(startup_plan=asdict(startup), decode_buckets=list(graphs.entries),
                                 optimizations=stages['optimizations'], weight_restore=stages['weight_restore'],
                                 live_kv_buckets=stages['live_kv_buckets'], **timing)
        if config.guard_decode_cost:
            receipt['stages']['live_kv_slots'] = stages['live_kv_slots']
        receipt['graph_materialize'] = dict(execution_binding_source='resident',
                                            warmup_forward_calls=0, graphs_retained=len(graphs.entries))
        if preparation is not None:
            preparation.slot = 1
            preparation.stats = {k: type(v)() for k,v in preparation.stats.items()}

    # Diagnostics retain a local GraphEntry reference between commands.
    # Clearing the dictionary alone would leave its graph alive while
    # collective storage is released. Drop every graph owner explicitly.
    graphs.close_prefill()
    prefill.attention = None
    if preparation is not None:
        preparation.close()
    if overlap is not None:
        overlap.close()
    graphs.close()
    if operators is not None:
        operators.close()
    cache.close()
    collective.close()
    dist.destroy_process_group()
    lifecycle.advance("closed")
    connection.send({"state": lifecycle.state, "rank": rank})


def _serve(connection, rank, config, lifecycle, group, layout, collective, cache, model, graphs,
           execution, prefill, overlap, preparation, geometry, bucket, capture_observations, bank=None):
    import torch
    import torch.distributed as dist
    chunk_calls = ep_local_batches = prefill_batches = prefill_tokens = 0
    command = connection.recv()
    if command.get('op') != 'commit_ready':
        raise RuntimeError("expected full-group readiness commit")
    if config.memory_isolation == 'kv':
        # The coordinator has checked capacity on every rank before commit_ready.
        cache.virtual.update({'commit': range(1, config.load_kv_groups), 'release': []})
    host_cpu = command['host_cpu']
    if host_cpu is not None:
        os.sched_setaffinity(0,{host_cpu})
    dist.barrier(group)
    lifecycle.advance("ready")
    from .worker_pipeline import WorkerPipeline
    pipeline = WorkerPipeline(torch.cuda.Event())
    # Create the event before serving; it is process-local, outside graphs.
    pipeline.event.record(collective.stream)
    pipeline.event.synchronize()
    token_relay = None
    if config.schedule.decode_relay:
        from ember.scheduling.token_relay import TokenRelay
        token_relay = TokenRelay(layout.relay_capacity, rank,
                                 local_slot=(rank//layout.attention_tp)*layout.decode_rows if config.schedule.owner_relay else None)
    prefill_async_submissions = decode_async_submissions = 0
    prefill_sample_submissions = 0
    adapter_replays = adapter_rows = 0
    overlapped_iterations = joined_async_submissions = 0
    mixed_forward_batches = mixed_forward_decode_rows = 0
    mixed_shapes = {}
    trace_shape = os.environ.get('EMBER_MIXED_PLAN_TRACE')
    mixed_plans = []
    if os.environ.get('EMBER_MIXED_PROFILE'):
        from experiments.mixed_profile import attach
        attach(os.environ['EMBER_MIXED_PROFILE'],rank,preparation,pipeline,collective.stream)
    if os.environ.get('EMBER_FA3_REPEAT'):
        from experiments.graph_schedule import attach_comparison
        attach_comparison(os.environ['EMBER_FA3_REPEAT'],rank,preparation)
    connection.send({"rank": rank, "state": lifecycle.state, "host_cpu":host_cpu})
    port = None
    def reply(payload):
        connection.send({**payload, 'completed': completed})
    while True:
        command = connection.recv()
        prepared_decode,prepared_prefill = (preparation.prepare(command,pipeline)
            if preparation is not None else (None,None))
        # Drain before VMM updates, attention.plan, shared input/workspace
        # writes, diagnostics, or teardown. Only DMA-safe host input and an
        # inactive prefill planning slot may be prepared before this boundary.
        pipeline.drain()
        completed = token_relay.collect() if token_relay is not None else {}
        if command['op'] in ('close', 'park'):
            if port is not None:
                port.close()
            torch.cuda.synchronize()
            dist.barrier(group)
            if os.environ.get('EMBER_PREFILL_KV_CHECK'):
                from experiments.startup_prime import probe
                probe(prefill, rank, os.environ['EMBER_PREFILL_KV_CHECK'])
                dist.barrier(group)
            lifecycle.advance("drained")
            return command['op']
        if command.get('kv_residency') is not None:
            with torch.cuda.stream(collective.stream):
                cache.virtual.update(command['kv_residency'])
        if command['op']=='kv_move':
            if port is None:
                from ember.cache.transfer_worker import Port
                port = Port()
            moved = sum(port.move(cache,rank,part,collective.stream)
                        for part in command.get('batch',(command,)))
            reply(dict(rank=rank,nbytes=moved))
            continue
        if command['op']=='kv_release':
            if port is not None:
                port.close()
            reply(dict(rank=rank))
            continue
        if command['op']=='kv_finish':
            port.finish()
            reply(dict(rank=rank))
            continue
        if command['op'] in ('kv_residency', 'kv_trim', 'kv_memory'):
            collective.stream.synchronize()
            free, total = torch.cuda.mem_get_info()
            reply({'rank': rank, 'kv_residency': cache.virtual.report() if cache.virtual is not None else None,
                             'device_used': total-free, 'memory': execution.memory_report()})
            continue
        if command["op"] == "execute":
            ticket = command.get('ticket')
            if ticket is not None:
                reply({'queued': True})
            with torch.cuda.stream(collective.stream):
                samples = graphs.execute(command["plan"], use_graph=config.mode != "eager",
                    sample=(rank%layout.attention_tp==0 if layout.private_rows else rank==0),
                    token_relay=token_relay if ticket is not None else None, ticket=ticket,
                    prepared=prepared_decode)
                if graphs.lora_graph is not None and (slots := getattr(command['plan'],'adapter_slots',())):
                    adapter_replays += 1
                    adapter_rows += len(slots)-slots.count(0)
                if ticket is not None:
                    pipeline.submit(collective.stream)
                    decode_async_submissions += 1
            if ticket is None:
                reply({"samples": samples})
        elif command['op'] == 'flush':
            reply({})
        elif command["op"] == "prefill":
            logits = prefill(command["chunk"], command["blocks"])
            with torch.cuda.stream(collective.stream):
                if logits is not None and rank == 0:
                    token = (logits if prefill.greedy_output else logits.argmax()).item()
                else:
                    collective.stream.synchronize()
                    token = None
            chunk_calls += 1
            reply({"token": token})
        elif command["op"] == "prefill_batch":
            chunks = command["chunks"]
            prefill_ticket = command.get('prefill_ticket')
            deferred = prefill_ticket is not None or not any(c.sample for c in chunks)
            joint = 'decode_plan' in command
            if deferred:
                # Accept this ordered command before launching its forward.
                # The coordinator can prepare/send one successor while this
                # worker submits kernels and the GPU executes them.
                reply({"samples": {}, "queued": True})
            with torch.cuda.stream(collective.stream):
                cache.copy_pages(command["copies"])
                if joint:
                    overlap.arm()
                    graphs.execute(command['decode_plan'], use_graph=config.mode != 'eager', sample=rank == 0,
                                   token_relay=token_relay, ticket=command['ticket'],prepared=prepared_decode)
                    decode_async_submissions += 1
                    overlapped_iterations += 1
            ep_local = command.get('ep_local', False)
            ep_local_batches += int(ep_local)
            mixed_decode = command.get('mixed_decode')
            logits = prefill.batch(chunks, command["block_tables"],prepared=prepared_prefill,
                                   token_relay=token_relay, mixed_decode=mixed_decode, ep_local=ep_local)
            with torch.cuda.stream(collective.stream):
                if prefill_ticket is not None:
                    ids = logits if prefill.greedy_output else logits.argmax(dim=-1)
                    token_relay.capture_rows(ids, tuple(c.request_id for c in chunks if c.sample),
                        prefill_ticket, offset=len(command['decode_plan'].tasks) if joint else 0)
                    prefill_sample_submissions += 1
                if deferred or joint:
                    pipeline.submit(collective.stream)
                if deferred:
                    prefill_async_submissions += 1
                    joined_async_submissions += int(joint)
                    samples = {}
                elif logits is not None and (rank == 0 or ep_local):
                    ids = (logits if prefill.greedy_output else logits.argmax(dim=-1)).cpu().tolist()
                    samples = dict(zip((c.request_id for c in chunks if c.sample), ids))
                else:
                    collective.stream.synchronize()
                    samples = {}
            mixed_rows = len(mixed_decode.tasks) if mixed_decode is not None else 0
            mixed_forward_batches += int(mixed_rows > 0)
            mixed_forward_decode_rows += mixed_rows
            if mixed_rows and prepared_prefill is not None:
                attention, packet, _ = prepared_prefill
                key = f'{packet[0]}x{len(chunks)}:{attention.wrapper._backend}'
                shape = mixed_shapes.setdefault(key, [0, 0, 0])
                shape[0] += 1
                shape[1] += mixed_rows
                shape[2] += packet[1]
                if key == trace_shape and rank == 0:
                    mixed_plans.append((list(attention.wrapper._plan_info),
                        [(c.start,len(c.token_ids),c.sample) for c in chunks],mixed_rows))
            chunk_calls += len(chunks) - mixed_rows
            prefill_batches += 1
            prefill_tokens += sum(len(c.token_ids) for c in chunks) - mixed_rows
            if not deferred:
                reply({"samples": samples, "queued": joint})
        elif command['op']=='draft_lookup':
            drafts = None
            if rank==0:
                from ember.execution.draft_lookup import lookup_batch
                with torch.cuda.stream(collective.stream):
                    drafts = lookup_batch(command['histories'],command['widths'],cache.key.device)
            reply(dict(drafts=drafts))
        elif command['op'] == 'sample_batch':
            from ember.execution.score_rows import score
            with torch.cuda.stream(collective.stream):
                ordinary = command.get('ordinary')
                if ordinary:
                    # The two streams own separate activation and communication
                    # arenas. Publish COW before either of them writes new KV.
                    cache.copy_pages(command['copies'])
                    overlap.arm()
                    entry = graphs.entries[graphs.bucket_rows[len(ordinary.tasks)]]
                    graphs._fill(entry,ordinary)
                    if token_relay is not None:
                        token_relay.resolve_inputs(entry,ordinary)
                    plain = graphs.replay(entry,ordinary)[:len(ordinary.tasks)]
                    overlapped_iterations += 1
                if command.get('adapters'):
                    is_prefill = 'chunks' in command
                    tasks = command['chunks'] if is_prefill else command['plan'].tasks
                    target = prefill.model if is_prefill else graphs.execution.model
                    with bank.route(target,command['adapters'],tasks,is_prefill):
                        values = score(command,rank,cache,graphs,prefill,token_relay)
                else:
                    values = score(command,rank,cache,graphs,prefill,token_relay)
                result = {'verified' if command.get('verify') else 'scores': values}
                if ordinary and rank==0:
                    result['ordinary'] = plain.cpu().tolist()
                reply(result)
        elif command['op'] in ('bind_adapter','unbind_adapter'):
            from ember.weights.batched_lora import AdapterBank
            if bank is None:
                bank = AdapterBank(model,config,rank,{})
            with torch.cuda.stream(collective.stream):
                result = bank.change(model,config,rank,graphs.lora_graph,command)
                collective.stream.synchronize()
            reply(result)
        elif command['op'] == 'stage_image':
            from ember.models.visual_tokens import stage
            torch.cuda.synchronize()
            reply(dict(rows=stage(model, command['features'], command['offset'])))
        elif command['op'] == 'set_lora':
            from ember.weights.lora import activate
            torch.cuda.synchronize()
            reply(activate(model, config, rank, command['adapter']))
        elif command["op"] == "prefill_numerics":
            from experiments.native_tp_prefill_numerics import check
            with torch.cuda.stream(collective.stream), cache.diagnostic_blocks(range(geometry.blocks)):
                reply(check(model, cache, prefill, collective, command["tokens"],
                                      graphs, command.get("forced"), command.get("dump")))
        elif command["op"] == "diagnose_decode":
            from experiments.decode_diagnosis import worker_diagnosis
            with torch.cuda.stream(collective.stream), cache.diagnostic_blocks(range(geometry.blocks)):
                reply(worker_diagnosis(command, rank, graphs, cache, collective, prefill))
        elif command["op"] == "resource_audit":
            from experiments.native_tp_resource_check import audit_worker
            reply(audit_worker(graphs, prefill, poison=command.get('poison', False)))
        elif command["op"] == "stats":
            reply({"rank": rank, "state": lifecycle.state,
                             "capture_calls": graphs.capture_calls,
                             "cuda_capture_calls": capture_observations["calls"],
                             "graph_replay_buckets": graphs.graph_replay_buckets,
                             "lora_replays": adapter_replays, "lora_rows": adapter_rows,
                             "score_replays": graphs.score_replays,
                             "decode_plan_reuses": execution.plan_reuses,
                             "eager_batch_sizes": graphs.eager_batch_sizes,
                             "live_kv_plans": {b:p.calls for b,p in execution.live_kv.items()},
                             "chunk_prefill_calls": chunk_calls,
                             "prefill_batch_calls": prefill_batches,
                             "ep_local_prefill_batches": ep_local_batches,
                             "prefill_tokens": prefill_tokens,
                             "overlapped_iterations": overlapped_iterations,
                             "joined_async_submissions": joined_async_submissions,
                             "mixed_forward_batches": mixed_forward_batches,
                             "mixed_forward_decode_rows": mixed_forward_decode_rows,
                             "mixed_shapes": mixed_shapes,
                             "mixed_plans": mixed_plans,
                             "prefill_graphs": prefill.graphs.report() if prefill.graphs is not None else None,
                             "worker_preparation": preparation.report() if preparation is not None else None,
                             "prefill_async_submissions": prefill_async_submissions,
                             "prefill_sample_submissions": prefill_sample_submissions,
                             "decode_async_submissions": decode_async_submissions,
                             "command_completion_fences": pipeline.fences,
                             "device_token_copies": token_relay.copied_tokens if token_relay is not None else 0,
                             "device_token_copy_segments": token_relay.copy_segments if token_relay is not None else 0,
                             "allocated_bytes": torch.cuda.memory_allocated(),
                             "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                             "kv_residency": cache.virtual.report() if cache.virtual is not None else None,
                             "lifecycle": lifecycle.history})
        elif command["op"] == "validate":
            import hashlib
            from ember.scheduling.scheduler import StepPlan, TokenTask
            checks = []
            traffic = {}
            with torch.cuda.stream(collective.stream), torch.inference_mode(), cache.diagnostic_blocks(
                    range((bucket + geometry.block_size - 1) // geometry.block_size)):
                for size, entry in graphs.entries.items():
                    # Idle-only validation owns and clears the entire KV store.
                    if size > geometry.total_slots:
                        raise ValueError("diagnostic bucket exceeds KV capacity")
                    offset = (getattr(collective,'attention_owner',0)*size if layout.private_rows else 0)
                    plan = StepPlan(tuple(TokenTask(str(row), offset + row + 1, 0, row,
                                                   (row,), 1, True) for row in range(size)))
                    graphs._fill(entry, plan)
                    entry.output.fill_(-1 if execution.greedy_output else float("nan"))
                    entry.graph.replay()
                    actual = entry.output.clone()
                    if command.get('owner_trace') and size==layout.decode_rows:
                        from experiments.extension_owner_trace import trace_owner_rows
                        with trace_owner_rows(collective,traffic):
                            expected = graphs._forward(entry,logits_required=True)
                    else:
                        expected = graphs._forward(entry, logits_required=True)
                    if execution.greedy_output:
                        expected = expected.argmax(dim=-1)
                    torch.cuda.synchronize()
                    if not bool(torch.isfinite(actual).all()):
                        raise AssertionError("graph did not overwrite finite logits")
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    checks.append({"batch": size, "max_absolute_error": (actual-expected).abs().max().item(),
                                   ('token_ids_sha256' if execution.greedy_output else 'logits_sha256'): hashlib.sha256(
                                       actual.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()})
                cache.zero()
                torch.cuda.synchronize()
            reply(dict(rank=rank, graphs=checks, traffic=traffic) if traffic else {"rank":rank,"graphs":checks})
        elif command["op"] == "teacher":
            from ember.scheduling.scheduler import StepPlan, TokenTask
            if len(command["tokens"]) + config.block_size > geometry.total_slots:
                raise ValueError("diagnostic context exceeds KV storage")
            if command.get('bucket_probe'):
                from experiments.extension_mixed import bucket_probe
                with torch.cuda.stream(collective.stream), torch.inference_mode(), cache.diagnostic_blocks(
                        range(1+(len(command['tokens'])+geometry.block_size-1)//geometry.block_size)):
                    result = bucket_probe(graphs,cache,command['tokens'],config.block_size)
                reply(result)
                continue
            entry = graphs.entries[1]
            from contextlib import nullcontext
            trace = nullcontext()
            if command.get('precision_trace'):
                from experiments.extension_precision import trace as precision_trace
                trace = precision_trace(model,collective,command['precision_trace'])
            if command.get('expert_trace'):
                from ember.execution.expert_trace import measure
                trace = measure(model,collective)
            with torch.cuda.stream(collective.stream), torch.inference_mode(), trace as info, cache.diagnostic_blocks(
                    range(1 + (len(command['tokens']) + geometry.block_size - 1) // geometry.block_size)):
                cache.zero()
                chunk_size = command.get("chunk_size", 0)
                if chunk_size:
                    from ember.scheduling.scheduler import ChunkPlan
                    tokens = command["tokens"]
                    slots = tuple(range(config.block_size, config.block_size + len(tokens)))
                    blocks = tuple(range(1, 1 + (len(tokens) + config.block_size - 1) // config.block_size))
                    for start in range(0, len(tokens), chunk_size):
                        end = min(start + chunk_size, len(tokens))
                        output = prefill(ChunkPlan("teacher", start, tuple(tokens[start:end]),
                            slots[start:end], slots[:start], end == len(tokens)), blocks, logits_required=True)
                        collective.stream.synchronize()
                    output = output.unsqueeze(0)
                else:
                    for position, token in enumerate(command["tokens"]):
                        slots = tuple(range(config.block_size, config.block_size + position + 1))
                        plan = StepPlan((TokenTask("teacher", token, position, slots[-1], slots, position + 1, False),))
                        graphs._fill(entry, plan)
                        if config.mode == "eager" or execution.greedy_output or command.get('precision_trace'):
                            output = graphs._forward(entry, logits_required=True)
                        else:
                            entry.graph.replay()
                            output = entry.output
                logits = output[0].float().cpu().tolist()
                cache.zero()
                torch.cuda.synchronize()
            reply({"rank": rank, "logits": logits} if info is None else dict(rank=rank,**info))
        else:
            raise ValueError("unknown worker operation")


def main(*, early_cuda=None):
    # Workers must not outlive a crashed/timed-out coordinator (Linux GPU host).
    import ctypes
    parent = int(os.environ["EMBER_TP_PARENT"])
    if os.name != "posix" or ctypes.CDLL(None).prctl(1, 15, 0, 0, 0) != 0:
        raise RuntimeError("Distributed workers require Linux parent-death supervision")
    if os.getppid() != parent:
        raise RuntimeError("coordinator exited before worker initialization")
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--control-fd", type=int, required=True)
    args = parser.parse_args()
    if early_cuda is None and os.environ.get('EMBER_EARLY_CUDA_INIT', '1') == '1':
        from threading import Thread
        state = {}
        def initialize_driver():
            state['started'] = time.perf_counter()
            try:
                driver = ctypes.CDLL('libcuda.so.1')
                driver.cuInit.argtypes = (ctypes.c_uint,)
                driver.cuDeviceGet.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_int)
                driver.cuDevicePrimaryCtxRetain.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_int)
                driver.cuDevicePrimaryCtxRelease.argtypes = (ctypes.c_int,)
                device = ctypes.c_int()
                context = ctypes.c_void_p()
                code = driver.cuInit(0)
                if code:
                    raise RuntimeError(f'early CUDA driver initialization failed: {code}')
                code = driver.cuDeviceGet(ctypes.byref(device), args.rank)
                if code:
                    raise RuntimeError(f'early CUDA driver device lookup failed: {code}')
                code = driver.cuDevicePrimaryCtxRetain(ctypes.byref(context), device.value)
                if code:
                    raise RuntimeError(f'early CUDA primary context failed: {code}')
                state['driver'], state['device'] = driver, device.value
            except BaseException as error:
                state['error'] = error
            finally:
                state['finished'] = time.perf_counter()
        thread = Thread(target=initialize_driver, name='ember-cuda-driver-init')
        thread.start()
        early_cuda = (thread, state)
    connection = Connection(args.control_fd)
    connection.send({"rank": args.rank, "pid": os.getpid()})
    try:
        request = connection.recv()
        if request.get('op') == 'prepare':
            from .resident_worker import prepare
            request = prepare(connection, args.rank, request, early_cuda)
            if request is None:
                return
        run(connection, args.rank, ParallelConfig(**request["config"]), request["identity"],
            request["rendezvous"], early_cuda, request["group_plan"], request["saved_attention"],
            request["replica_group"], request.get("lora"), request.get("adapters"))
    except BaseException:
        message = traceback.format_exc()
        try:
            connection.send({"error": message, "rank": args.rank})
        finally:
            print(message, flush=True)
        raise
    finally:
        connection.close()
        if early_cuda is not None:
            thread, state = early_cuda
            thread.join()
            if 'driver' in state:
                state['driver'].cuDevicePrimaryCtxRelease(state['device'])


if __name__ == "__main__":
    main()
