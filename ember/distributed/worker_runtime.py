"""Rank-local startup and teardown, shared by native, SAVE and LOAD."""
from contextlib import ExitStack
from dataclasses import asdict, replace
import os
from pathlib import Path
import time

from ember.execution.planning import GroupPlan
from .config import Lifecycle
from .initialization import _prepare_backend_imports, _prepare_triton_key, bind_device


class WorkerRuntime:
    """Own one rank through graph handover, service and optional resident reloads."""
    layers = initial_row = None

    def __init__(self, rank, config, identity, group_plan):
        self.rank = rank
        self.config = config
        self.identity = identity
        self.group_plan = group_plan

    def run(self, connection, rendezvous, early_cuda, saved_attention, replica_group, lora, adapters):
        with ExitStack() as cleanup:
            self._configure(early_cuda, replica_group)
            self._initialize(early_cuda, rendezvous, lora, cleanup)
            self._load_model(replica_group, cleanup)
            self._allocate_storage(saved_attention, cleanup)
            self._bind_decode()
            self._bind_prefill(connection, cleanup)
            self._materialize(cleanup)
            self._finish_prefill()
            self._publish(lora, adapters)
            self._serve(connection)
            self._close(connection)

    def _configure(self, early_cuda, replica_group):
        from ember.execution.startup import StartupPlan
        self.audit = os.environ.get('EMBER_IMPORT_AUDIT') == '1'
        if self.audit:
            from ember.execution.startup import import_snapshot
            self.imports = dict(entry=import_snapshot())
        self.group_plan = self.group_plan or GroupPlan.resolve(self.config, self.identity['model']['model_type'],model=self.identity['model'])
        option = os.environ.get('EMBER_EXECUTION_IMAGE')
        if option not in (None, '0', '1'):
            raise ValueError('EMBER_EXECUTION_IMAGE must be 0 or 1')
        self.portable = self.group_plan.startup.image_family
        self.saving_image = self.config.mode == 'save' and (option == '1' or bool(self.portable))
        self.image_layout = self.saving_image or bool(self.group_plan.images)
        if self.config.mode == 'load' and option == '1' and not self.image_layout:
            raise ValueError('execution image requested without an image SAVE')
        self.use_image = self.config.mode == 'load' and self.image_layout and option != '0'
        if self.use_image and self.portable:
            # A portable SAVE also supports ordinary module binding when the
            # deployment has no native reader or intentionally disables overlap.
            from ember.execution.startup import can_bind_image
            self.use_image = can_bind_image(self.config,self.group_plan,os.environ,replica_group)
            if not self.use_image and option=='1':
                raise ValueError('explicit image LOAD requires direct indexed transfer')
        self.resident = early_cuda is not None and early_cuda[1].get('resident', False)
        self.deferred = self.resident and early_cuda[1].get('prepare_image', False)
        if self.resident and not (self.use_image and self.config.elastic_kv and self.config.prefill_decode_overlap):
            raise ValueError('resident workers require an image with elastic KV and private prefill')
        if self.config.mode == 'save' and os.environ.get('EMBER_RESIDENT_WEIGHTS') == '1' and not self.saving_image:
            raise ValueError('resident weights require an execution image SAVE')
        self.startup = StartupPlan.bind(self.config, self.group_plan.startup, early_cuda=early_cuda is not None, image=self.use_image)
        if replica_group is not None and not (self.startup.native_library and self.startup.artifacts.weight_index):
            raise ValueError('DP weight AllGather requires native indexed LOAD')
        self.prefill_init_plan = self.startup.artifacts.prefill_init
        self.prefill_aot = self.startup.artifacts.prefill_aot
        self.external_ops = self.config.operator_backend == 'vllm'
        if self.external_ops and self.layers:
            raise ValueError('progressive loading requires the original operator image')
        self.flashinfer_aot = self.startup.artifacts.flashinfer_aot
        self.ep_prefill_aot = (self.startup.artifacts.ep_prefill_aot and
                          (self.config.mode == 'save' or os.environ.get('EMBER_EP_PREFILL_AOT', '1') != '0'))
        phase = os.environ.get('EMBER_IMAGE_STARTUP', 'off')
        if phase not in ('off', 'comm', 'operators', 'full') or (phase != 'off' and not (self.saving_image or self.use_image)):
            raise ValueError('EMBER_IMAGE_STARTUP requires an execution image and off/comm/operators/full')
        if self.deferred and not (self.prefill_init_plan and self.config.prefill_graphs and self.config.uses_init_plan):
            raise ValueError('weightless preparation requires both initialization plans and prefill graphs')
        self.record_init = self.saving_image and phase != 'off'
        self.record_comm = self.record_init and self.config.pack_tp_buffers
        if self.record_init and not self.record_comm and phase != 'operators':
            raise ValueError('saving a communication plan requires packed TP buffers')
        self.bind_comm = self.use_image and phase in ('comm', 'full')
        self.bind_ops = self.use_image and phase in ('operators', 'full')
        from ember.graphs.persistence import RankArchive
        self.rank_archive = str(Path(self.config.archive) / f"rank_{self.rank}") if self.config.archive else None
        self.snapshot = RankArchive(self.rank_archive) if self.config.mode == 'load' else None
        self.restore, self.reason = self.startup.weight_restore(self.config, self.group_plan.weight_transfers, self.rank, replica_group,
                                                 image=self.use_image)

    def _initialize(self, early_cuda, rendezvous, lora, cleanup):
        """Overlap early transfer and import work with primary-context initialization."""
        self.trace = None
        if self.layers and os.getenv('EMBER_LOAD_TRACE') == '1':
            import resource
            import sys
            samples = {}
            def mark(name):
                usage = resource.getrusage(resource.RUSAGE_THREAD)
                samples[name] = dict(t=time.perf_counter(),cpu=time.thread_time(),
                    runnable_ns=int(Path('/proc/thread-self/schedstat').read_text().split()[1]),
                    major=usage.ru_majflt,minor=usage.ru_minflt,preempt=usage.ru_nivcsw,
                    symbolic='torch.fx.experimental.symbolic_shapes' in sys.modules)
            self.trace = mark
            mark('entry')
        def open_image():
            from ember.execution.image import ExecutionImage, require_supported
            require_supported(self.config, self.group_plan, self.identity['model']['model_type'])
            if self.use_image:
                return ExecutionImage(self.snapshot, self.group_plan, self.rank)

        self.image = self.saved_layout = self.incoming = None
        self.primary = early_cuda[1].get('primary') if early_cuda is not None else None
        if self.primary is not None:
            if not self.use_image or self.restore != 'root':
                raise ValueError('native LOAD needs an execution image and direct root transfer: ' + self.reason)
            from ember.weights.weight_layout import WeightLayout
            from ember.weights.native_load import NativeLoad
            begin = time.perf_counter()
            self.image = open_image()
            image_time = time.perf_counter() - begin
            if not self.deferred:
                self.saved_layout = WeightLayout.restore(self.image.contracts['weight_layout'], self.snapshot.record['resources'])
                self.incoming = NativeLoad(self.primary, self.snapshot.path, self.config, self.group_plan, self.rank, self.saved_layout,
                                      hold=not self.resident, layers=self.layers)
                cleanup.callback(self.incoming.close)
            submitted = time.perf_counter() - begin
        if self.trace:
            self.trace('before_torch')

        prepare_key = self.config.mode == 'load' and not self.bind_ops and (self.prefill_aot or self.startup.artifacts.moe_aot)
        if prepare_key:
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(1, thread_name_prefix='ember-startup')
            key = pool.submit(_prepare_triton_key)
            pool.shutdown(wait=False)
        import torch
        worker_threads = os.environ.get('EMBER_WORKER_CPU_THREADS')
        if worker_threads:
            torch.set_num_threads(int(worker_threads))
        self.service_threads = torch.get_num_threads()

        if lora is not None and not self.deferred:
            from ember.weights.lora import prefetch
            self.pending_adapter = prefetch(lora)
        self.lifecycle = Lifecycle()
        self.capture_observations = {"calls": 0}
        original_capture_begin = torch.cuda.CUDAGraph.capture_begin
        config, capture_observations = self.config, self.capture_observations
        def observed_capture_begin(graph, *args, **kwargs):
            capture_observations["calls"] += 1
            if config.mode == "load":
                raise RuntimeError("CUDA capture is forbidden in the native LOAD lifecycle")
            return original_capture_begin(graph, *args, **kwargs)
        torch.cuda.CUDAGraph.capture_begin = observed_capture_begin
        self.stages = {'startup_plan': asdict(self.startup)}
        if self.trace:
            self.trace('torch')
            self.stages.update(host_trace=samples, startup_cpus=sorted(os.sched_getaffinity(0)))
        self.started = time.perf_counter()
        if self.image_layout and self.primary is None:
            self.image = open_image()
            if self.image is not None:
                self.stages['image_read'] = time.perf_counter() - self.started
        elif self.primary is not None:
            self.stages.update(image_read=image_time, native_submission=submitted, native_bootstrap=True)
        self.operators = self.init = None
        if self.bind_comm or self.bind_ops:
            self.init = self.image.program.get('startup')
            if not self.init or self.init['version'] != (2 if self.external_ops else 1):
                raise ValueError('missing or incompatible image operator plan; create a new SAVE')
            if self.bind_comm and not (self.init.get('decode') and self.init.get('prefill')):
                raise ValueError('execution image has no packed communication plan')
            if self.bind_ops:
                from ember.execution.image_startup import Operators
                self.operators = Operators(Path(self.rank_archive), self.init)
                cleanup.callback(self.operators.close)
            self.stages['image_startup'] = dict(communication=self.bind_comm, operators=self.bind_ops)
        if (not self.use_image and not self.startup.preload_host and early_cuda is not None
                and os.environ.get('EMBER_MODEL_META_PREWARM', '1') == '1'):
            prewarm_started = time.perf_counter()
            with torch.device('meta'):
                torch.nn.Linear(4, 4)
                torch.nn.Embedding(4, 4)
            self.stages['model_meta_prewarm'] = time.perf_counter() - prewarm_started
        self.layout = self.group_plan.layout
        communication = self.group_plan.communication
        self.bucket, self.capacity = communication.bucket, communication.rows
        self.dtype = getattr(torch, self.config.dtype)

        def declare(group, topology=None):
            from ember.models.adapter import model_adapter
            adapter = model_adapter(self.config, self.identity["model"], self.group_plan)
            self.stages['adapter_ready'] = time.perf_counter() - self.started
            slots = adapter.config.num_experts_per_tok if self.group_plan.experts.logical_partitions else 0
            return adapter, communication.bind(group, adapter.config.hidden_size, self.dtype, topology,
                                               layout=self.layout,route_slots=slots)

        self.meta_model = None
        if self.image is not None:
            self.global_config = self.image.config
            self.collective = communication.bind(None, self.global_config.hidden_size, self.dtype, (self.rank, self.config.world_size))
            if self.layers and os.getenv('EMBER_LOAD_HOST_FAST') == '1':
                import torch.distributed._symmetric_memory as symm
                self.collective.flat_binding = (hasattr(symm, '_should_use_implicit_mempool')
                    and hasattr(symm, 'get_mem_pool') and hasattr(symm._SymmetricMemory, 'empty_strided_p2p'))
                self.stages['flat_binding'] = self.collective.flat_binding
        elif self.startup.early_meta:
            begin = time.perf_counter()
            self.adapter, self.collective = declare(None, (self.rank, self.config.world_size))
            self.meta_model = self.adapter.create_meta_model(self.collective, self.dtype)
            self.stages['early_model_meta'] = time.perf_counter() - begin
        if self.startup.preload_host and not self.external_ops:
            # Host modules only. Keep CUDA bindings after device selection and
            # FlashInfer imports after exact CuTe selects its package layout.
            begin = time.perf_counter()
            if self.trace:
                self.trace('before_host')
            if self.image is None or not self.collective.flat_binding:
                import torch.fx.experimental.symbolic_shapes
            if self.trace:
                self.trace('strides')
            import cutlass
            import tvm_ffi
            import jinja2
            self.stages['aot_host_imports'] = time.perf_counter() - begin
            if self.trace:
                self.trace('host')
        if self.startup.early_backend:
            begin = time.perf_counter()
            if self.external_ops:
                from ember.execution.vllm_ops import preload
                preload()
                # Only the fused TP reduction needs FlashInfer. Without an
                # archived SM90 target, let it bind after device selection.
                if (self.startup.overlap_comm and self.init
                        and self.init['signature']['capability'] == [9, 0]):
                    from ember.models.exact_cute_norm import preload_tp_backend
                    preload_tp_backend(dense=False)
            else:
                from ember.models.exact_cute_norm import preload_tp_backend
                preload_tp_backend(communication=self.startup.overlap_comm)
            self.stages['backend_imports'] = time.perf_counter() - begin
            self.stages['torch_cuda_before_device'] = torch.cuda.is_initialized()
        if self.incoming is not None and not self.resident:
            if self.trace:
                self.trace('backend')
            if inherited := self.primary.state.get('inherited_cpus'):
                # Keep reader teams disjoint but let Gloo and graph builders
                # use the launcher's entire NUMA mask during rendezvous.
                os.sched_setaffinity(0, inherited)
            self.incoming.admit()
        self.prepared_reader = None
        if self.restore != 'model':
            import ctypes
            if not hasattr(ctypes.CDLL(self.startup.native_library), 'ember_transfer_planned'):
                self.restore, self.reason = 'model', 'native transfer library has no plan support'
        if self.image is not None and self.restore != 'root':
            raise ValueError('execution image requires root transfer: ' + self.reason)
        self.stages['weight_restore'] = dict(mode=self.restore, reason=self.reason)
        if self.restore != 'model' and self.incoming is None:
            from ember.weights.weight_index import IndexedWeights
            from ember.weights.weight_transfer import SLOT_BYTES
            begin = time.perf_counter()
            self.snapshot.verify()
            saved = self.snapshot.record['execution_resources']['contracts']['weight_layout']
            if not self.deferred:
                self.prepared_reader = IndexedWeights(Path(self.rank_archive), self.config.model, None, self.rank, self.config.world_size,
                                                 self.group_plan.weight_indices[self.rank], self.group_plan.weight_transfers[self.rank])
                cleanup.callback(self.prepared_reader.close)
                self.prepared_reader.prepare_host(SLOT_BYTES, saved['views'])
            if self.restore in ('layout', 'root'):
                from ember.weights.weight_layout import WeightLayout
                self.saved_layout = WeightLayout.restore(saved, self.snapshot.record['resources'])
            self.stages['weight_host_prepare'] = time.perf_counter() - begin
        if prepare_key:
            waiting = time.perf_counter()
            self.stages['triton_key'] = key.result()
            self.stages['triton_key_wait'] = time.perf_counter() - waiting

        self.group = bind_device(self.rank, self.config, early_cuda, self.resident, self.startup,
                                 rendezvous, self.rank_archive, self.snapshot, self.stages, self.started)
        if self.trace:
            self.trace('bound')
        if self.snapshot is not None:
            self.stages['archive_verified_monotonic'] = self.snapshot.verified_at
        if self.meta_model is None and self.image is None:
            self.adapter, self.collective = declare(self.group)
        else:
            self.collective.bind_group(self.group)
        if self.image is None:
            self.global_config = self.adapter.config
        self.stages['collective_constructed'] = time.perf_counter() - self.started

    def _weight_shards(self, model):
        if self.prepared_reader is not None:
            if self.saved_layout is None:
                self.prepared_reader.model = model
            return self.prepared_reader
        if self.startup.artifacts.weight_index:
            from ember.weights.weight_index import IndexedWeights, WeightIndex
            if self.config.mode == 'save':
                self.weight_index = WeightIndex(model, self.config.model, self.rank, self.config.world_size)
            elif self.native_weights:
                return IndexedWeights(Path(self.rank_archive), self.config.model, model, self.rank,
                                      self.config.world_size, self.group_plan.weight_indices[self.rank],
                                      self.group_plan.weight_transfers[self.rank] if self.group_plan.weight_transfers else None)
        if self.packed_weights and self.config.mode == 'load':
            from ember.weights.packed_weights import read_rank_weights
            return read_rank_weights(self.rank_archive, self.config.model, model, self.rank, self.config.world_size)
        return self.adapter.weight_shards(model, self.collective, self.weight_index)

    def _load_model(self, replica_group, cleanup):
        import torch

        self.delayed_weights = self.config.uses_init_plan or self.config.overlap_weight_loading
        self.weight_threads = os.environ.get('EMBER_WEIGHT_CPU_THREADS') if self.config.mode == 'load' else None
        self.packed_weights = self.config.uses_init_plan and os.environ.get('EMBER_PACKED_WEIGHTS') == '1'
        early_weights = self.startup.on_storage
        self.native_weights = self.startup.native_library
        self.weight_index = None
        self.startup_weights = self.incoming
        def start_weights(model):
            from ember.weights.weight_pipeline import WeightPipeline
            from ember.resources.resource_runtime import workspace_scope
            if self.weight_threads:
                torch.set_num_threads(int(self.weight_threads))
            self.startup_weights = WeightPipeline(model, self._weight_shards(model), scope=workspace_scope(),
                                             native_library=self.native_weights, replica_group=replica_group,
                                             read_files=self.startup.read_files, weight_layout=self.saved_layout)
            cleanup.callback(self.startup_weights.close)
            self.startup_weights.start()
            if self.startup.transfer:
                self.startup_weights.start_transfer(self.rank)
            if self.startup.preload_host and self.startup.artifacts.moe_aot:
                from ember.execution.moe_aot import prepare_moe_modules
                begin = time.perf_counter()
                prepare_moe_modules()
                self.stages['moe_host_imports'] = time.perf_counter() - begin
        if self.startup.read_files:
            import gc
            collections = gc.get_stats()[2]['collections']
        if self.saved_layout is not None:
            from ember.resources.resource_runtime import workspace_scope
            self.saved_layout.allocate(workspace_scope(), 'cuda', deferred=self.deferred, incoming=self.incoming)
            cleanup.callback(self.saved_layout.close)
            if self.restore == 'root' and not self.deferred and self.incoming is None:
                start_weights(None)
        callback = start_weights if early_weights and self.restore != 'root' else None
        if self.image is not None:
            if self.portable:
                from ember.execution.split_image import SplitImage
                self.model = SplitImage(self.image,self.saved_layout,self.collective)
                self.stages['image_bound_monotonic'] = time.perf_counter()
            else:
                from ember.execution.image_ops import BoundImage
                self.model = BoundImage(self.image, self.saved_layout, self.operators,
                                        operator_config=self.config if self.external_ops else None)
            self.stages['execution_image'] = self.model.report()
        else:
            self.model = self.adapter.create_model(self.collective, self.dtype, deferred=self.delayed_weights, meta_model=self.meta_model,
                                         on_storage=callback, weight_layout=self.saved_layout, image_layout=self.image_layout)
        if self.config.w8a8:
            from ember.models.weight_only import bind_w8a8
            self.stages['w8a8'] = bind_w8a8(self.model)
        if self.external_ops:
            self.stages['operator_backend'] = self.model.dense_ops.contract
        elif self.prefill_aot and self.model.prepared_norm.contract.get('binding') != 'direct-installed-cute-functions-v1':
            raise ValueError('prefill AOT requires the qualified exact CuTe norm backend')
        if self.flashinfer_aot:
            from ember.execution.flashinfer_aot import stage_libraries
            if self.config.mode == 'load':
                begin = time.perf_counter()
                self.stages['flashinfer_aot'] = stage_libraries(Path(self.rank_archive), saving=False)
                self.stages['flashinfer_stage_seconds'] = time.perf_counter() - begin
        if self.startup.read_files:
            self.stages['model_full_collections'] = gc.get_stats()[2]['collections'] - collections
        if self.config.weight_packing and self.config.mode == 'load':
            wl = self.model.weight_layout
            self.stages['weight_views_begin_monotonic'] = wl.views_begin
            self.stages['weight_views_end_monotonic'] = wl.views_end
            self.stages['weight_root_monotonic'] = (self.incoming.metrics['mapped_monotonic'] if self.incoming else wl.root_ready)
            if hasattr(wl, 'cursors'):
                self.stages['weight_cursors'] = wl.cursors
        if self.audit:
            from ember.execution.startup import import_snapshot
            self.imports['model'] = import_snapshot()
        self.stages['model_created'] = time.perf_counter() - self.started
        if self.startup.overlap_comm and not self.startup.early_backend:
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(1, thread_name_prefix='ember-bind')
            self.backend = pool.submit(_prepare_backend_imports, self.rank)
            pool.shutdown(wait=False)
        if hasattr(self.model, 'startup_breakdown'):
            self.stages['model_build_breakdown'] = self.model.startup_breakdown
        if self.deferred:
            self.stages['weights_deferred'] = True
        elif early_weights:
            self.stages['weight_on_storage'] = True
        elif self.config.overlap_weight_loading:
            start_weights(self.model)
        elif self.weight_threads:
            torch.set_num_threads(int(self.weight_threads))

    def _allocate_storage(self, saved_attention, cleanup):
        import torch
        from ember.cache.kv_cache import CacheGeometry, PagedKVStore

        self.geometry = CacheGeometry(self.global_config.num_hidden_layers, self.config.num_blocks, self.config.block_size,
                                 self.model.config.num_key_value_heads, self.global_config.head_dim)
        from ember.resources.workspace_plan import plan_attention
        from ember.cache.capacity_plan import plan_kv_capacity
        from ember.cache.kv_cache import kv_resource_specs
        self.attention_policy, self.workspace_plan = plan_attention(self.config, self.model.config, saved=saved_attention,
            capability=torch.cuda.get_device_capability(), torch_version=torch.__version__,
            workspace=self.image.workspace if self.image is not None else None)
        kv_type = 'float8_e4m3fn' if self.config.kv_dtype=='fp8' else self.config.dtype
        latent = (self.model.config.latent_layout(self.geometry.blocks,self.geometry.block_size,kv_type)
                  if hasattr(self.model.config,'latent_layout') else None)
        if self.config.kv_dtype=='fp8':
            if not self.attention_policy.tensor_core or torch.cuda.get_device_capability() < (8,9):
                raise ValueError('FP8 KV requires tensor core paged attention and E4M3 support')
            self.stages['kv_storage'] = dict(dtype=kv_type, scale=1., query=self.config.dtype)
        if (self.external_ops or self.image_layout and not self.portable) and not self.attention_policy.tensor_core:
            raise ValueError('execution image requires fused paged tensor-core decode')
        if self.image is not None:
            if self.config.memory_isolation == 'attention':
                self.attention_policy = replace(self.attention_policy, shared_float=False)
            self.kv_capacity = self.image.kv_capacity
            self.geometry = replace(self.geometry, blocks=self.kv_capacity.blocks)
        else:
            if self.config.memory_isolation == 'attention':
                from ember.resources.resource_plan import compile_plan
                if not self.attention_policy.shared_float:
                    raise ValueError('attention isolation requires qualified shared scratch')
                self.workspace_plan = compile_plan(self.workspace_plan.resources, self.workspace_plan.operations)
                self.attention_policy = replace(self.attention_policy, shared_float=False)
            kv_specs = latent.resources() if latent else kv_resource_specs(self.geometry,kv_type)
            self.kv_capacity = plan_kv_capacity(self.workspace_plan, kv_specs,
                base_blocks=self.config.num_blocks, max_batch=self.config.max_batch, max_context=self.config.max_context,
                block_size=self.config.block_size, automatic=self.config.auto_kv_capacity,
                virtual_capacity=bool(self.config.device_memory_budget_mib))
            self.geometry = replace(self.geometry, blocks=self.kv_capacity.blocks)
            if self.config.shared_blas_workspace:
                from ember.resources.blas_workspace import compute_workspace_plan
                self.workspace_plan = compute_workspace_plan(self.workspace_plan, isolation=self.config.memory_isolation)
        store, options = PagedKVStore, {}
        if 'ember_windows_v1' in self.identity['model']:
            from ember.cache.layer_attention import WindowedKVStore
            if self.config.reclaim_windows:
                from ember.cache.window_memory import ReclaimingKVStore
                store = ReclaimingKVStore
                if self.snapshot is not None:
                    options['saved'] = self.snapshot.record['execution_resources']['contracts']['kv_residency']
            else:
                store = WindowedKVStore
            options['windows'] = tuple(self.identity['model']['ember_windows_v1'])
        if latent:
            from ember.cache.latent import LatentKVStore
            latent = replace(latent,blocks=self.geometry.blocks)
            self.geometry = latent.geometry
            self.cache = LatentKVStore(latent,device='cuda',elastic=self.config.elastic_kv,
                                  foundry=self.config.mode in ('save','load'))
            if self.config.elastic_kv and self.config.mla_fusion:
                self.model.model.mla_slots = self.cache.virtual.plan.write_slots
            self.stages['mla'] = latent.contract()
            if self.config.mla_fusion:
                self.stages['mla_prepare'] = 'shared-angles-fused-write-v1'
        else:
            self.cache = store(self.geometry, device="cuda", dtype=self.dtype, kv_dtype=getattr(torch,kv_type),
                          elastic=self.config.elastic_kv, foundry=self.config.mode in ('save','load'), **options)
        if self.cache.groups:
            self.stages['attention_groups'] = list(self.cache.groups)
        self.scratch = None
        saved_scratch = self.image.contracts.get('resident_scratch') if self.image is not None else None
        if saved_scratch is not None or (self.config.mode == 'save' and os.environ.get('EMBER_RESIDENT_SCRATCH') == '1'):
            if not (self.image_layout and self.config.prefill_graphs and self.config.elastic_kv and
                    (saved_scratch is not None or self.model.weight_layout.mapping is not None)):
                raise ValueError('reclaimable scratch requires a resident image with elastic KV and prefill graphs')
            from ember.resources.resident_scratch import ResidentScratch
            prime_bytes = (128 * self.model.config.hidden_size * self.dtype.itemsize
                           if self.deferred and self.startup.prime_prefill and not self.config.memory_isolation else 0)
            self.scratch = ResidentScratch(self.workspace_plan, saved_scratch, prime_bytes=prime_bytes)
            cleanup.callback(self.scratch.close)
        self.activation_arena = None
        self.step_resources = None
        if self.config.activation_arena or self.config.operator_resources:
            from ember.resources.activation_arena import ActivationArena
            from ember.resources.resource_runtime import workspace_scope
            if self.image is not None:
                self.activation_arena = ActivationArena.from_image(self.image.arena, self.image.activation_plan,
                                                              workspace_scope(), self.cache.key.view(self.dtype), scratch=self.scratch)
                self.model.bind(self.collective, self.activation_arena.tensors)
                self.stages['image_bound_monotonic'] = time.perf_counter()
            else:
                self.activation_arena = ActivationArena(self.model,self.capacity,workspace_scope(),
                                                   share=self.config.memory_isolation != 'activations',
                                                   operator_resources=self.config.operator_resources, scratch=self.scratch)
            from ember.resources.step_resources import StepResources
            self.step_resources = StepResources(self.bucket,self.capacity,self.config.max_context,self.config.block_size,
                                            workspace_scope(),adapter_slots=bool(self.config.lora_graph))
            if self.external_ops:
                self.step_resources.padding_slot = -1

    def _bind_decode(self):
        import torch
        import torch.distributed as dist
        from ember.graphs.graph_manager import GraphManager

        self.lifecycle.advance("resources_ready")
        storage_stage = "model_storage_and_kv_ready" if self.delayed_weights else "weights_and_kv_ready"
        self.stages[storage_stage] = time.perf_counter() - self.started
        self.collective.prepare(saved=self.init['decode'] if self.bind_comm else None, record=self.record_comm)
        if self.startup.overlap_comm and not self.startup.early_backend:
            waiting = time.perf_counter()
            self.stages['backend_imports'] = self.backend.result()
            self.stages['backend_import_wait'] = time.perf_counter() - waiting
        self.stages['collective_prepare'] = self.collective.prepare_seconds
        if self.config.decode_reduce_norm:
            begin = time.perf_counter()
            from .reduce_norm import ReduceNorm
            self.collective.reduce_norm = ReduceNorm(self.group, self.bucket, self.global_config.hidden_size,
                                                     enable_pdl=self.config.decode_reduce_pdl)
            self.stages['reduce_norm'] = time.perf_counter() - begin
        self.lifecycle.advance("communication_ready")
        self.stages['communication_monotonic'] = time.perf_counter()
        if self.trace:
            self.trace('peers')
        self.stages['communication_ready'] = self.stages['communication_monotonic'] - self.started
        self.compatibility = {
            # TorchVersion is a str subclass. Pickling it imports torch in an
            # otherwise CPU-only coordinator while it receives the Ready packet.
            **self.identity, "rank": self.rank, "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
            "collective": self.collective.algorithm, "kv_geometry": asdict(self.geometry),
            "kv_capacity": self.kv_capacity.description(),
        }
        self.mla_bundle = (self.config.mla_fusion and self.config.decode_fastpath and
                      (self.config.mode=='save' or (self.snapshot and 'mla_bundle' in self.snapshot.record['compatibility'])))
        if self.mla_bundle:
            self.compatibility['mla_bundle'] = 'rotary-candidate-select-v1'
        if self.config.attention == "flashinfer":
            import importlib.metadata
            self.compatibility["flashinfer"] = importlib.metadata.version("flashinfer-python")
            if self.config.fa3_fence:
                from pathlib import Path as LibraryPath
                from flashinfer.jit import env as jit_env
                self.fixed_fa3=LibraryPath(self.config.fa3_fence).resolve()
                if (self.compatibility["flashinfer"]!='0.7.4' or tuple(self.compatibility['capability'])!=(9,0)
                        or self.fixed_fa3.stem!=self.fixed_fa3.parent.name):
                    raise ValueError('incompatible private FA3 AOT library')
                jit_env.FLASHINFER_AOT_DIR=self.fixed_fa3.parent.parent
        self.stages['compatibility_ready'] = time.perf_counter() - self.started
        from ember.execution.decode import DecodeExecutionPlan
        from ember.execution.execution_backend import bind_initialization
        input_staging = self.group_plan.input_staging
        self.execution = DecodeExecutionPlan(self.model, self.cache, max_context=self.config.max_context,
            attention_backend=self.config.attention, input_staging=input_staging,
            native_decode=self.config.decode_fusion, resource_providers=(self.collective,),
            workspace_prefill=bool(self.config.prefill_chunk_size), workspace_config=self.config,
            workspace_plan=self.workspace_plan, attention_policy=self.attention_policy,
            activation_arena=self.activation_arena, step_resources=self.step_resources,
            reuse_attention_plan=self.layout.attention_dp > 1 and os.environ.get('EMBER_EP_PLAN_REUSE', '0') == '1')
        self.stages['execution_ready'] = time.perf_counter() - self.started
        self.graphs = GraphManager(self.model, self.cache,
                                max_batch=self.layout.decode_rows, decode_plan=self.config.decode_plan,
                                max_context=self.config.max_context,
                                mode=self.config.mode, archive=self.rank_archive, attention_backend=self.config.attention,
                                profile=False, input_staging=input_staging,
                                native_decode=self.config.decode_fusion, execution=self.execution,
                                init_plan=bind_initialization(self.config, self.cache, self.collective, prefill_init=self.prefill_init_plan))
        if self.config.lora_graph:
            from ember.weights.graph_lora import GraphFactors
            self.graphs.lora_graph = GraphFactors(self.model,self.config,self.rank,self.step_resources)
            self.execution.resource_providers += (self.graphs.lora_graph,)
        if self.config.score_graph:
            from ember.execution.score_buffer import ScoreBuffer
            self.graphs.score_buffer = ScoreBuffer(self.model,max(self.graphs.entries))
            self.execution.resource_providers += (self.graphs.score_buffer,)
            self.stages['score_buffer'] = self.graphs.score_buffer.report()
        self.graphs.defer_weights = self.deferred
        self.graphs.archive_snapshot = self.snapshot
        self.graphs.capture_stream = self.collective.stream
        self.stages['decode_buckets'] = list(self.graphs.entries)
        self.stages['graph_manager_ready'] = time.perf_counter() - self.started
        if self.startup.preload_host:
            import sys
            self.stages['dynamo_loaded'] = 'torch._dynamo' in sys.modules
        if self.config.shared_blas_workspace:
            from ember.resources.blas_workspace import BlasWorkspace
            self.execution.blas_workspace = BlasWorkspace(self.execution.workspace('blas.float'),self.collective.stream)
            self.execution.resource_providers += (self.execution.blas_workspace,)
        dist.barrier(self.group)
        self.stages['pregraph_barrier_ready'] = time.perf_counter() - self.started
        self.weights = None
        if self.config.uses_init_plan and not self.deferred:
            self.weights = self.startup_weights
            if self.weights is None:
                from ember.weights.weight_pipeline import WeightPipeline
                from ember.resources.resource_runtime import workspace_scope
                self.weights = WeightPipeline(self.model, self._weight_shards(self.model),scope=workspace_scope())
        if self.startup_weights is not None and not self.config.uses_init_plan:
            self.startup_weights.consume()
            self.stages['weight_data_ready'] = time.perf_counter() - self.started
            self.stages['weight_pipeline'] = dict(self.startup_weights.metrics)

    def _create_prefill(self):
        from ember.execution.prefill import PrefillExecutionPlan
        prefill_workspace = (self.execution.workspace('prefill.float')
                             if self.config.prefill_chunk_size and self.config.attention == 'flashinfer' else None)
        overlap = None
        if self.config.prefill_decode_overlap:
            from ember.execution.prefill_overlap import PrefillOverlap
            overlap = PrefillOverlap(self.model, self.collective, self.activation_arena, self.config, self.bucket, self.capacity,
                                     saved=self.init['prefill'] if self.bind_comm else None, record=self.record_comm)
            self.stages['prefill_collective_prepare'] = overlap.collective.prepare_seconds
            self.stages['prefill_peer_monotonic'] = time.perf_counter()
        prefill_model = self.model.private_prefill(overlap) if self.image is not None and overlap is not None else self.model
        prefill = PrefillExecutionPlan(prefill_model, self.cache, overlap.stream if overlap else self.collective.stream, self.config, self.rank,
                                      workspace=overlap.workspace if overlap else prefill_workspace,
                                      step_resources=overlap.step if overlap else self.step_resources,
                                      collective=overlap.collective if overlap else self.collective)
        if overlap is not None:
            prefill.output_scope = overlap.execution_scope
        return prefill,overlap,prefill_workspace

    def _warm_prefill_startup(self, *, before_capture=False):
        import torch

        from ember.scheduling.scheduler import ChunkPlan
        saved_graphs = self.prefill.graphs
        if before_capture:
            self.prefill.graphs = None  # The eager diagnostic runs before these graphs are captured.
        try:
            count = min(2, self.config.block_size, self.config.prefill_chunk_size)
            self.prefill(ChunkPlan("warmup", 0, (1,) * count, tuple(range(count)), (), True), (0,))
            if self.config.device_memory_budget_mib:
                warm_chunks,warm_tables,next_page = [],[],0
                for i in range(self.config.max_batch):
                    count = min(self.config.max_context,self.capacity//self.config.max_batch+(i<self.capacity%self.config.max_batch))
                    pages = tuple(range(next_page,next_page+(count+self.config.block_size-1)//self.config.block_size))
                    slots = tuple(range(next_page*self.config.block_size,next_page*self.config.block_size+count))
                    warm_chunks.append(ChunkPlan(str(i),0,(1,)*count,slots,(),True))
                    warm_tables.append(pages);next_page += len(pages)
                with torch.cuda.stream(self.collective.stream), self.cache.virtual.diagnostic_blocks(range(next_page)):
                    self.prefill.batch(warm_chunks,warm_tables)
            self.collective.stream.synchronize()
        finally:
            self.prefill.graphs = saved_graphs

    def _bind_prefill(self, connection=None, cleanup=None):
        self.prefill = None
        if self.startup.artifacts.serial_shapes:
            from ember.graphs.serial_prefill import SerialPrefillGraphs
            self.prefill,self.overlap,prefill_workspace = self._create_prefill()
            self.prefill.graphs = SerialPrefillGraphs(self.prefill,prefill_workspace,self.startup.artifacts.serial_shapes,
                                                 self.graphs.graph_memory.pool)
            self.stages['prefill_plan_source'] = 'serial-archive' if self.snapshot else 'serial-schedule'
            self.stages['prefill_plan_calls'] = len(self.prefill.graphs.entries)
        elif self.config.prefill_graphs:
            from ember.graphs.prefill_graphs import PrefillGraphs
            self.prefill,self.overlap,prefill_workspace = self._create_prefill()
            self.stages['prefill_plan_monotonic'] = time.perf_counter()
            initial_job = None
            if self.layers:
                from ember.execution.progressive import start, resume, join, enqueue_tail
                from ember.models.exact_cute_norm import prefill_norm_artifacts
                packet = connection.recv()
                self.stages['image_kernels'] = self.operators.bind(self.model, self.cache, self.collective)
                prefill_norm_artifacts(self.model, Path(self.rank_archive), saving=False)
                during_build = self.startup.prime_prefill and self.attention_policy.prime_during_build
                early = bool(packet['batches']) and (not during_build or
                        sum(len(c.token_ids) for c in packet['batches'][0][0]) > self.config.prefill_chunk_size)
                if early:
                    # Preserve live pages. Group zero is cleared on VMM commit.
                    self.graphs.init_plan.reset = lambda: self.collective.reset_for_restore(private_prefill=True)
                    initial_job = start(self, self.weights, packet, background=True)
            saved_layouts = None
            if (self.snapshot is not None and self.prefill_init_plan and not self.config.mixed_backbone
                    and (self.image is not None or os.environ.get('EMBER_SAVED_PREFILL_PLANS') == '1')):
                contract = self.snapshot.record['execution_resources']['contracts']['prefill_graphs']
                if contract['version'] != 1 or contract['slots'] != 2:
                    raise ValueError('unsupported prefill graph contract')
                saved_layouts = contract['plan_layouts']
            try:
                self.prefill.graphs = PrefillGraphs(self.prefill, self.overlap, self.config.mode,
                                                    saved_layouts=saved_layouts, private_prefill=initial_job is not None)
            finally:
                if initial_job is not None:
                    initial_events = initial_job.result()
            if self.layers and not during_build and early:
                join(self, self.weights, initial_events)
                resume(self, self.weights, packet['batches'][1:])
            queued = (initial_job is not None and during_build and len(packet['batches']) == 2
                      and os.getenv('EMBER_LOAD_QUEUE_TAIL') == '1')
            if queued:
                from concurrent.futures import ThreadPoolExecutor
                pool = ThreadPoolExecutor(1, thread_name_prefix='prefill-tail')
                cleanup.callback(pool.shutdown)
                tail = pool.submit(enqueue_tail, self, self.weights, packet['batches'][1])
                pool.shutdown(wait=False)
            self.stages['prefill_plan_source'] = 'archive' if saved_layouts is not None else 'online'
            self.stages['prefill_plan_calls'] = sum(e.attention.plan_calls for e in self.prefill.graphs.entries
                                              if not e.mixed)
        if self.prefill is not None:
            self.graphs.prefill_graphs = self.prefill.graphs
            self.execution.resource_providers += (self.prefill.graphs,)
        self.stages['prefill_bound_monotonic'] = time.perf_counter()
        if self.trace:
            self.trace('plans')
        self.stages['prefill_graphs_ready'] = self.stages['prefill_bound_monotonic'] - self.started
        if self.prefill_init_plan and self.config.mode == 'save':
            self.graphs.prefill_startup_warmup = lambda: self._warm_prefill_startup(before_capture=True)
        if self.startup.prime_prefill:
            from ember.execution.prefill_prime import prime_prefill
            # No graph is launched between restore submission and handover.
            # Reserve the BLAS prefix for the prime GEMM on the same worker stream.
            if self.config.shared_blas_workspace:
                from ember.resources.blas_workspace import BLAS_BYTES
                prefill_workspace = prefill_workspace[BLAS_BYTES:]
            # Small plans may need a new CUDA allocator segment for the first
            # eager op. Wait until the recorded allocation region is closed.
            self.graphs.prime_after_restore = not self.attention_policy.prime_during_build
            def prime():
                if self.layers and during_build:
                    if early:
                        if not queued:
                            join(self, self.weights, initial_events)
                            resume(self, self.weights, packet['batches'][1:])
                    else:
                        start(self, self.weights, packet)
                if self.bind_ops and not self.layers:
                    begin = time.perf_counter()
                    self.stages['image_kernels'] = self.operators.bind(self.model, self.cache, self.collective)
                    self.stages['image_kernel_bind'] = time.perf_counter() - begin
                prime_prefill(self.model, self.cache, self.collective.stream, prefill_workspace)
            self.graphs.prime_eager = prime
            if self.layers and during_build and early and queued:
                def finish_tail():
                    self.weights.metrics['progressive']['tail_wait'] = time.perf_counter()
                    tail.result()
                    join(self, self.weights, initial_events)
                self.graphs.join_prefill = finish_tail
        elif self.bind_ops and not self.layers:
            self.stages['image_kernels'] = self.operators.bind(self.model, self.cache, self.collective)

    def _materialize(self, cleanup):
        import torch

        if self.audit:
            from ember.execution.startup import import_snapshot
            self.imports['before_materialize'] = import_snapshot()
        self.stages['before_materialize'] = time.perf_counter() - self.started
        self.graphs.materialize(self.compatibility, weight_pipeline=self.weights)
        if self.trace:
            self.trace('restored')
        # Transfer drained. The model now owns the root until graph teardown.
        cleanup.pop_all()
        # Startup callbacks own rank state and are never used after materialization.
        self.graphs.prime_eager = self.graphs.prefill_startup_warmup = None
        if not self.external_ops and self.config.mode=='load' and not self.cache.groups and os.environ.get('EMBER_DECODE_LIVE_KV')=='1':
            from ember.execution.live_kv import bind_live_kv
            self.execution.live_kv = bind_live_kv(self.execution, self.graphs.entries)
        self.stages['live_kv_buckets'] = list(self.execution.live_kv)
        if self.config.guard_decode_cost:
            self.stages['live_kv_slots'] = {b:plan.layout[0] for b,plan in self.execution.live_kv.items()}
        self.stages['materialized_monotonic'] = time.perf_counter()
        if self.mla_bundle:
            from ember.execution.mla_startup import archive_or_bind
            stage = time.perf_counter()
            self.operators,self.stages['mla_bundle'] = archive_or_bind(Path(self.rank_archive),self.model,self.cache,self.collective,
                                                             saving=self.config.mode=='save')
            self.stages['mla_bundle_seconds'] = time.perf_counter()-stage
        if self.startup.artifacts.standalone_norm:
            from ember.models.exact_cute_norm import prefill_norm_artifacts
            stage = time.perf_counter()
            prefill_norm_artifacts(self.model,Path(self.rank_archive),saving=self.config.mode=='save',
                                   rms_only=True,all_hidden=True)
            self.stages['standalone_norm'] = dict(width=self.model.config.hidden_size,seconds=time.perf_counter()-stage)
        if self.prefill_aot and not self.layers and not self.external_ops:
            from ember.models.exact_cute_norm import prefill_norm_artifacts
            stage = time.perf_counter()
            prefill_norm_artifacts(self.model, Path(self.rank_archive), saving=self.config.mode == 'save')
            self.stages['prefill_aot'] = time.perf_counter() - stage
        if self.flashinfer_aot:
            from ember.execution.flashinfer_aot import stage_libraries, verify_libraries
            if self.config.mode == 'save':
                self.stages['flashinfer_aot'] = stage_libraries(Path(self.rank_archive), saving=True)
            else:
                verify_libraries(self.stages['flashinfer_aot'])
        if self.config.fa3_fence:
            if str(self.fixed_fa3) not in Path('/proc/self/maps').read_text():
                raise RuntimeError('FA3 private module was not bound')
            self.stages['fa3_fence']=str(self.fixed_fa3)
        if self.config.mixed_backbone in ('buckets-v1','buckets-v2'):
            from ember.execution.mixed_buckets import bind_rows
            self.prefill.graphs.compatible_rows=bind_rows(self.prefill,self.config.mode,self.group,self.stages)
            if os.environ.get('EMBER_MIXED_HIDDEN_AUDIT')=='1':
                self.prefill.graphs.replay=self.prefill.graphs.audit_replay
            if os.environ.get('EMBER_ABLATE_PREFILL_2048_16')=='1':
                # Keep both restored slots, planner and page tables. Only the
                # execution decision switches to the identical eager model call.
                for entry in self.prefill.graphs.by_shape[(2048,16)]:
                    entry.attention.graph_entry=None
        if self.weight_threads:
            torch.set_num_threads(self.service_threads)
        if self.weight_index is not None:
            self.stages['weight_index'] = self.weight_index.write(Path(self.rank_archive))
            if self.saving_image:
                from ember.execution.image import compile_image
                if self.record_init:
                    from ember.execution.image_startup import compile_startup
                    begin = time.perf_counter()
                    self.init = compile_startup(Path(self.rank_archive), self.model, self.cache, self.collective, self.overlap.collective)
                    self.stages['image_compile_startup'] = time.perf_counter() - begin
                self.stages['execution_image'] = compile_image(Path(self.rank_archive), self.model, self.activation_arena,
                                                          self.group_plan, self.stages['weight_index'], self.rank, startup=self.init)
        if self.packed_weights and self.config.mode == 'save':
            from ember.weights.packed_weights import write_rank_weights
            stage = time.perf_counter()
            self.stages['packed_weights'] = write_rank_weights(self.rank_archive, self.config.model, self.model,
                self.adapter.weight_shards(self.model, self.collective), self.rank, self.config.world_size)
            self.stages['packed_weights']['seconds'] = time.perf_counter() - stage
        if self.config.decode_reduce_norm:
            self.collective.reset_for_restore()
        if self.config.uses_init_plan and not self.deferred:
            self.stages['weight_data_ready'] = time.perf_counter() - self.started
            self.stages['weight_pipeline'] = dict(self.weights.metrics)

    def _finish_prefill(self):
        import torch

        if self.prefill is None:
            self.prefill,self.overlap,prefill_workspace = self._create_prefill()
        if self.prefill_init_plan and self.config.mode == 'load':
            # InitPlan restores driver allocations, not the FlashInfer wrapper's
            # current-process backend selection required by WorkerPreparation.
            stage = time.perf_counter()
            count = min(2, self.config.block_size, self.config.prefill_chunk_size)
            self.prefill.attention.plan(past_slots=(), write_slots=tuple(range(count)), blocks=(0,),
                page_size=self.config.block_size, num_qo_heads=self.model.config.num_attention_heads,
                num_kv_heads=self.model.config.num_key_value_heads, head_dim=self.model.config.head_dim,
                dtype=self.cache.key.dtype)
            self.stages['prefill_plan_bind'] = time.perf_counter() - stage

        if self.config.schedule.local_prefill and not (getattr(self.model, 'ep_vocab_shard', False)
                                         and hasattr(self.model, 'ep_execution_contract')):
            raise ValueError('EP prefill DP needs EMBER_EP_EXECUTION_FUSION=1 and EMBER_EP_VOCAB_SHARD=1')
        def bind_expert_objects():
            from ember.execution.moe_aot import moe_artifacts
            stage = time.perf_counter()
            self.stages['moe_objects'] = moe_artifacts(Path(self.rank_archive), saving=self.config.mode == 'save')
            self.stages['moe_bind_seconds'] = time.perf_counter() - stage

        # Eager expert prefill is outside the decode capture pool. Export after
        # the SAVE warmup and bind before the real LOAD warmup on the live stream.
        if self.startup.artifacts.moe_aot and self.config.mode == 'load':
            bind_expert_objects()
        def bind_ep_prefill():
            from ember.execution.moe_aot import ep_prefill_artifacts
            stage = time.perf_counter()
            self.stages['ep_prefill_aot'] = ep_prefill_artifacts(Path(self.rank_archive), self.model,
                                                            saving=self.config.mode == 'save')
            self.stages['ep_prefill_bind_seconds'] = time.perf_counter() - stage

        if self.ep_prefill_aot and self.config.mode == 'load':
            bind_ep_prefill()
        if self.config.prefill_chunk_size and not self.prefill_init_plan:
            stage = time.perf_counter()
            self._warm_prefill_startup()
            self.stages['prefill_warmup_seconds'] = time.perf_counter() - stage
        if self.startup.artifacts.moe_aot and self.config.mode == 'save':
            bind_expert_objects()
        if self.ep_prefill_aot:
            if self.config.mode == 'save':
                bind_ep_prefill()
            else:
                from ember.execution.flashinfer_aot import verify_libraries
                verify_libraries(self.stages['ep_prefill_aot'], operator='moe_utils')
        self.stages['prefill_warmup_forward_calls'] = (0 if self.prefill_init_plan and self.config.mode == 'load'
                                                  else int(bool(self.config.prefill_chunk_size))
                                                  + int(bool(self.config.device_memory_budget_mib)))
        self.preparation = None
        if self.config.worker_prepare_overlap:
            from .worker_preparation import WorkerPreparation
            self.preparation = WorkerPreparation(self.prefill, self.graphs)
        if self.scratch and self.use_image and not self.config.shared_blas_workspace:
            # The first eager prefill GEMM would otherwise claim its private BLAS
            # workspace after the KV budget had already been published.
            before = torch.cuda.memory_allocated()
            with torch.cuda.stream(self.overlap.stream):
                torch.cuda.current_blas_handle()
            self.stages['private_blas_bytes'] = torch.cuda.memory_allocated() - before
        self.stages["prefill_ready"] = time.perf_counter() - self.started
        torch.cuda.synchronize()
        if self.initial_row:
            torch.cuda.empty_cache()

    def _bind_adapters(self, plans, stats):
        import torch

        if self.graphs.lora_graph is not None:
            self.graphs.lora_graph.reset()
            stats['lora_graph'] = self.graphs.lora_graph.report()
        if plans:
            from ember.weights.batched_lora import AdapterBank
            active = AdapterBank(self.model,self.config,self.rank,plans,graph=self.graphs.lora_graph)
            torch.cuda.current_stream().synchronize()
            stats['adapters'] = active.report()
            return active

    def _publish(self, lora, adapters):
        import torch
        import torch.distributed as dist

        # A prepared resident image has no mapped weights until activation.
        if lora is not None and not self.deferred:
            from ember.weights.lora import activate
            self.stages['lora'] = activate(self.model, self.config, self.rank, lora, prepared=self.pending_adapter)
            del self.pending_adapter

        dist.barrier(self.group)
        if not self.deferred:
            self.bank = self._bind_adapters(adapters,self.stages)
            self.execution.resources.publish_ready()
        self.lifecycle.advance("graphs_ready")
        if self.config.mode == "load" and self.graphs.capture_calls:
            raise RuntimeError("LOAD must never capture or fall back")
        from ember.execution.capabilities import optimization_report
        self.stages['optimizations'] = optimization_report(self.config, self.startup, self.attention_policy, self.collective,
                                                      self.stages, self.graphs)
        self.stages["graphs_ready_monotonic"] = time.perf_counter()
        self.stages["graphs_ready"] = self.stages["graphs_ready_monotonic"] - self.started
        self.binding = None
        if self.resident and self.saved_layout.mapping is not None:
            from .resident_worker import ResidentBinding
            self.binding = ResidentBinding(self.rank, self.config, self.group_plan, self.rank_archive, self.saved_layout, self.cache, self.graphs,
                                      self.collective, self.overlap)
        self.receipt = {"rank": self.rank, "state": self.lifecycle.state, "capture_calls": self.graphs.capture_calls,
                         "attention_profile": self.attention_policy.name, "budget_snapshot": None,
                         "cuda_capture_calls": self.capture_observations["calls"],
                         "stages": self.stages, "graph_materialize": self.graphs.materialize_seconds,
                         "collective": self.collective.algorithm, "compatibility": self.compatibility,
                         "pointers": self.collective.pointers(), "kv_capacity": self.kv_capacity.description(),
                         "resource_memory": self.execution.memory_report(),
                         "kv_residency": self.cache.virtual.plan.description() if self.cache.virtual is not None else None,
                         "activation_arena": self.activation_arena.report() if self.activation_arena is not None else None}
        if self.primary is not None and self.config.worker_cpu_affinity:
            self.receipt['gpu_node'] = self.primary.numa_node()

    def _serve(self, connection):
        import torch
        from ember.execution.capabilities import optimization_report
        from ember.execution.startup import import_snapshot
        from .dispatch import serve

        while True:
            if self.deferred:
                self.lifecycle.prepare_image()
                request = self.binding.park(connection, prepared=dict(
                    graph_materialize=self.graphs.materialize_seconds, seconds=self.stages['graphs_ready'],
                    capture_calls=self.capture_observations['calls'], prefill_calls=self.stages['prefill_warmup_forward_calls'],
                    private_blas_bytes=self.stages.get('private_blas_bytes', 0),
                    scratch_mapped_bytes=self.scratch.mapping.report()['resident_bytes'] if self.scratch else 0,
                    weight_pipeline=self.stages.get('weight_pipeline')))
            else:
                if self.config.device_memory_budget_mib:
                    free, total = torch.cuda.mem_get_info()
                    self.receipt['budget_snapshot'] = dict(total_bytes=total, device_used_bytes=total-free,
                                                       kv_resident_bytes=self.cache.virtual.report()['resident_bytes'])
                if self.audit:
                    self.receipt['stages']['imports'] = dict(self.imports, ready=import_snapshot())
                if self.binding is not None:
                    self.receipt['resident'] = self.binding.receipt()
                connection.send(self.receipt)
                action = serve(connection, self)
                del self.bank
                if action == 'close':
                    break
                if self.binding is None:
                    raise RuntimeError('this archive cannot be parked')
                request = self.binding.park(connection)
            if request.get('op') == 'close':
                break
            # Native transfer takes its reader width from torch.get_num_threads().
            # Match first LOAD before starting H2D and restore the serving width.
            if self.weight_threads:
                torch.set_num_threads(int(self.weight_threads))
            if request.get('lora') is not None:
                from ember.weights.lora import prefetch
                pending_adapter = prefetch(request['lora'])
            adapters = request.get('adapters')
            timing = self.binding.reload(request, self.native_weights, primary=self.primary,
                                         runtime=self, connection=connection)
            if self.audit:
                self.imports = dict(reloaded=import_snapshot())
            # Reload has replaced all pages, including any previously merged projections.
            if getattr(self.model, '_active_lora', None) is not None:
                self.model._active_lora = None
            if request.get('lora') is not None:
                from ember.weights.lora import activate
                timing['lora'] = activate(self.model, self.config, self.rank, request['lora'], prepared=pending_adapter)
                del pending_adapter
            if self.weight_threads:
                torch.set_num_threads(self.service_threads)
            self.bank = self._bind_adapters(adapters,timing)
            if self.deferred:
                self.execution.resources.publish_ready()
                self.stages['weight_pipeline'] = timing['weight_pipeline']
                self.stages['optimizations'] = optimization_report(self.config, self.startup, self.attention_policy, self.collective,
                                                              self.stages, self.graphs)
                self.deferred = False
            self.lifecycle.reactivate()
            self.receipt['stages'] = dict(startup_plan=asdict(self.startup), decode_buckets=list(self.graphs.entries),
                                     optimizations=self.stages['optimizations'], weight_restore=self.stages['weight_restore'],
                                     live_kv_buckets=self.stages['live_kv_buckets'], **timing)
            if self.config.guard_decode_cost:
                self.receipt['stages']['live_kv_slots'] = self.stages['live_kv_slots']
            self.receipt['graph_materialize'] = dict(execution_binding_source='resident',
                                                warmup_forward_calls=0, graphs_retained=len(self.graphs.entries))
            if self.preparation is not None:
                self.preparation.slot = 1
                self.preparation.stats = {k: type(v)() for k,v in self.preparation.stats.items()}

    def _close(self, connection):
        import torch.distributed as dist

        # Diagnostics retain a local GraphEntry reference between commands.
        # Clearing the dictionary alone would leave its graph alive while
        # collective storage is released. Drop every graph owner explicitly.
        self.graphs.close_prefill()
        self.prefill.attention = None
        if self.preparation is not None:
            self.preparation.close()
        if self.overlap is not None:
            self.overlap.close()
        self.graphs.close()
        if self.operators is not None:
            self.operators.close()
        self.cache.close()
        self.collective.close()
        dist.destroy_process_group()
        self.lifecycle.advance("closed")
        connection.send({"state": self.lifecycle.state, "rank": self.rank})
