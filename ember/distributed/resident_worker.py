"""Rank-local prewarm, park and resume barriers for a retained execution image."""
from datetime import timedelta
import os
from pathlib import Path
import time


def _memory(rank):
    import torch
    free, total = torch.cuda.mem_get_info()
    return dict(pid=os.getpid(), rank=rank, used_bytes=total-free)


def prepare(connection, rank, request, early_cuda):
    """No model, archive, tokenizer, weight files or GPU graph is selected yet."""
    started = time.perf_counter()
    import torch
    import torch.distributed as dist
    from ember.graphs.graph_manager import GraphManager
    from ember.distributed.collective import Collective
    from ember.models.exact_cute_norm import preload_tp_backend
    import torch.fx.experimental.symbolic_shapes
    import cutlass
    import tvm_ffi
    import jinja2
    preload_tp_backend()
    from ember.execution.image_ops import BoundImage
    from ember.execution.image_startup import Operators
    from ember.execution.decode import DecodeExecutionPlan
    from ember.weights.native_weights import prepare_plan
    from cuda.bindings import driver
    if early_cuda is None:
        raise ValueError('resident workers require early CUDA initialization')
    thread, state = early_cuda
    collected = 0.
    if state.get('primary') is not None:
        # Drain cycles left by backend imports before the model is selected.
        import gc
        begin = time.perf_counter()
        if gc.isenabled():
            gc.collect(2)
        collected = time.perf_counter() - begin
    thread.join()
    if state.get('error') is not None:
        raise state['error']
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo', init_method=request['rendezvous'], rank=rank,
                            world_size=request['world_size'], timeout=timedelta(seconds=request['timeout']))
    state['resident'] = True
    dist.barrier()
    connection.send(dict(state='warm', seconds=time.perf_counter()-started, import_gc=collected,
                         driver_seconds=state['finished']-state['started'], **_memory(rank)))
    request = connection.recv()
    if request.get('op') == 'close':
        dist.destroy_process_group()
        connection.send(dict(state='closed', rank=rank))
        return None
    state['prepare_image'] = request.get('op') == 'prepare_image'
    return request


class ResidentBinding:
    def __init__(self, rank, config, plan, archive, weights, cache, graphs, collective, overlap):
        self.rank, self.config, self.plan = rank, config, plan
        self.archive, self.weights = Path(archive), weights
        self.cache, self.graphs = cache, graphs
        self.main, self.private = collective, overlap.collective
        self.affinity = os.sched_getaffinity(0)
        self.kv = cache.virtual
        self.mapping = weights.mapping
        self.scratch = graphs.execution.activation_arena.scratch

    def receipt(self):
        import torch
        return dict(**_memory(self.rank), weight=self.mapping.report(),
                    reserved_bytes=torch.cuda.memory_reserved(), allocated_bytes=torch.cuda.memory_allocated(),
                    kv_bytes=self.kv.report()['resident_bytes'],
                    scratch=(self.scratch.mapping.report() if self.scratch else
                             dict(virtual_bytes=0, resident_bytes=0)),
                    graphs=[id(e.graph) for e in self.graphs.entries.values()],
                    prefill=[id(e.graph) for e in self.graphs.prefill_graphs.entries])

    def park(self, connection, *, prepared=None):
        import torch
        import torch.distributed as dist
        # The serving loop already drained outstanding graph submissions. Fence
        # the two communication domains before retiring their data generation.
        self.main.reset_for_restore()
        self.private.reset_for_restore()
        self.kv.update(dict(commit=(), release=sorted(self.kv.mapped)))
        if prepared is None:
            self.mapping.park()
        if self.scratch:
            if prepared is not None:
                prepared['before_scratch_unmap'] = _memory(self.rank)['used_bytes']
            self.scratch.park()
            if prepared is not None:
                prepared['after_scratch_unmap'] = _memory(self.rank)['used_bytes']
        # Diagnostic logits and request-only temporaries must not reduce the
        # next activation's measured KV budget. Live graph owners stay pinned.
        torch.cuda.empty_cache()
        os.sched_setaffinity(0, self.affinity)
        torch.cuda.synchronize()
        dist.barrier()
        if prepared is None:
            connection.send(dict(state='parked', **self.receipt()))
        else:
            connection.send(dict(state='prepared', preparation=prepared, **self.receipt()))
        while True:
            request = connection.recv()
            if request.get('op') != 'memory':
                return request
            connection.send(_memory(self.rank))

    def reload(self, request, native_library, *, primary=None, runtime=None, connection=None):
        import torch
        import torch.distributed as dist
        from .config import ParallelConfig
        from ember.resources.resource_runtime import workspace_scope
        from ember.weights.weight_index import IndexedWeights
        from ember.weights.weight_pipeline import WeightPipeline
        from ember.weights.weight_transfer import SLOT_BYTES
        from contextlib import ExitStack

        if ParallelConfig(**request['config']) != self.config or request['group_plan'] != self.plan:
            raise ValueError('parked execution image differs from requested LOAD')
        started = time.perf_counter()
        with ExitStack() as cleanup:
            if primary is not None:
                from ember.weights.native_load import NativeLoad
                layers = request.get('layer_plan')
                pipeline = NativeLoad(primary, self.archive, self.config, self.plan, self.rank, self.weights,
                                      layers=layers[self.rank] if layers else None)
                cleanup.callback(pipeline.close)
                root_ready = pipeline.adopt(self.mapping, self.weights.plan.slots[0].nbytes)
            else:
                reader = IndexedWeights(self.archive, self.config.model, None, self.rank, self.config.world_size,
                                        self.plan.weight_indices[self.rank], self.plan.weight_transfers[self.rank])
                cleanup.callback(reader.close)
                reader.prepare_host(SLOT_BYTES, self.weights.views)
                self.mapping.commit()
                root_ready = time.perf_counter()
                pipeline = WeightPipeline(None, reader, scope=workspace_scope(), native_library=native_library,
                                          read_files=True, weight_layout=self.weights)
                cleanup.callback(pipeline.close)
                pipeline.metrics['reader_threads'] = torch.get_num_threads()
                pipeline.start()
                pipeline.start_transfer(self.rank)
            if self.scratch:
                self.scratch.resume()
            # All new requests receive fresh logical pages and relay state.
            self.kv.peak_bytes = self.kv.commits = self.kv.releases = 0
            self.kv.update(dict(commit=(0,), release=()))
            self.graphs.graph_replay_buckets.clear()
            self.graphs.eager_batch_sizes.clear()
            self.graphs.execution.plan_reuses = 0
            for plan in self.graphs.execution.live_kv.values():
                plan.calls = 0
            prefill = self.graphs.prefill_graphs
            prefill.tokens = prefill.replays = 0
            for entry in prefill.entries:
                entry.replays = 0
            if request.get('layer_plan'):
                from ember.execution.progressive import run
                run(runtime, pipeline, connection.recv())
            pipeline.finish_transfer()
        torch.cuda.synchronize()
        dist.barrier()
        return dict(weight_pipeline=dict(pipeline.metrics), weight_root_monotonic=root_ready,
                    graphs_ready_monotonic=time.perf_counter(), reload_seconds=time.perf_counter()-started)
