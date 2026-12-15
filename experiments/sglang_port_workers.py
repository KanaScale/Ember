"""Experiment hooks for SGLang 3e966530, Qwen3-32B BF16 TP4 and Foundry LOAD."""
import json
import multiprocessing as mp
from multiprocessing import resource_tracker
import os
from pathlib import Path
import time

_workers = {}
_pending = None
clock = time.perf_counter


def trace(rank, event, **data):
    path = Path(os.environ['SG_PORT_RUN']) / f'rank{rank}.jsonl'
    with path.open('a') as f:
        print(json.dumps(dict(event=event, at=clock(), rank=rank, **data)), file=f)


def _bootstrap(receiver, rank):
    trace(rank, 'spawn')
    if 'SG_PORT_CUDART' in os.environ:
        from concurrent.futures import ThreadPoolExecutor
        import ctypes as ct

        def select_device():
            rt = ct.CDLL(os.environ['SG_PORT_CUDART'])
            current = ct.c_int()
            if rt.cudaSetDevice(rank) or rt.cudaGetDevice(ct.byref(current)) or current.value != rank:
                raise RuntimeError('could not select the assigned CUDA device')
            trace(rank, 'context')
            return rt

        with ThreadPoolExecutor(max_workers=1) as pool:
            context = pool.submit(select_device)
            from sglang.srt.managers.scheduler import run_scheduler_process
            # Keep the runtime loaded until scheduler shutdown.
            runtime = context.result()
    else:
        from sglang.srt.managers.scheduler import run_scheduler_process
    trace(rank, 'imports')
    with receiver:
        args, env = receiver.recv()
    if args[2:4] != (rank, rank):
        raise ValueError('requires identity TP to local device mapping')
    os.environ.update(env)
    trace(rank, 'dispatch')
    run_scheduler_process(*args)


def start_workers():
    # Start fresh interpreters in the timed parent, before its SGLang imports.
    ctx = mp.get_context('spawn')
    resource_tracker.ensure_running()
    old = dict(os.environ)
    os.environ.update(LD_PRELOAD=old['SG_PORT_PRELOAD'], FOUNDRY_MODE='load',
                      CUDA_DEVICE_MAX_CONNECTIONS='8', TRTLLM_ENABLE_PDL='1',
                      CUTE_DSL_LOG_LEVEL='30', CUTE_DSL_LOG_TO_CONSOLE='1')
    try:
        for rank in range(4):
            read, send = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_bootstrap, args=(read, rank))
            os.environ['FOUNDRY_SPAWN_T0_NS'] = str(time.perf_counter_ns())
            proc.start()
            read.close()
            _workers[rank] = proc, send
    finally:
        for key in set(os.environ) - old.keys():
            del os.environ[key]
        os.environ.update(old)


def dispatch(target, args):
    # Preserve SGLang's actual server_args, rendezvous, launch checks and Ready pipe.
    rank = args[3]
    if target.__name__ != 'run_scheduler_process' or os.environ['FOUNDRY_MODE'] != 'load':
        raise RuntimeError('unexpected scheduler or mode')
    if os.environ['LD_PRELOAD'] != os.environ['SG_PORT_PRELOAD']:
        raise RuntimeError(f"unexpected hook path {os.environ['LD_PRELOAD']}")
    proc, send = _workers[rank]
    env = {k:v for k,v in os.environ.items()
           if k.startswith(('SGLANG_', 'NCCL_', 'FOUNDRY_', 'CUDA_', 'TORCH_', 'CUTE_'))
           and k != 'FOUNDRY_SPAWN_T0_NS'}
    with send:
        send.send((args, env))
    del _workers[rank]
    return proc


def close_unused():
    for proc, send in _workers.values():
        send.close()
        if proc.is_alive():
            proc.terminate()
        proc.join()


class OrderedParameters:
    """Bind a SAVE weight index to the named SGLang views, independent of registration order."""
    def __init__(self, model, schema):
        self.params = dict(model.named_parameters())
        self.names = [item[0] for item in schema]
        if self.params.keys() != set(self.names) or len(self.names) != len(self.params):
            raise ValueError(f"parameter mismatch {sorted(self.params.keys() ^ set(self.names))[:6]}")
        for name, shape, dtype in schema:
            t = self.params[name]
            if list(t.shape) != shape or str(t.dtype) != dtype or not t.is_contiguous():
                raise ValueError((name, t.shape, t.dtype, shape, dtype))

    def named_parameters(self):
        return ((name, self.params[name]) for name in self.names)


def verify_coverage(schema, ops):
    from math import prod
    ends = {n: prod(shape) * 2 for n,shape,dtype in schema if dtype == 'torch.bfloat16'}
    if len(ends) != len(schema):
        raise ValueError('requires unique BF16 parameters')
    offsets = dict.fromkeys(ends, 0)
    for _, _, name, offset, n, width, _, pad, pair in sorted(ops, key=lambda op:(op[2],op[3])):
        if pair or pad or offset != offsets[name] or n <= 0 or width <= 0:
            raise ValueError(f'incomplete or overlapping weight shard for {name}')
        offsets[name] += n * width
    if offsets != ends:
        raise ValueError('incomplete destination coverage')
    return sum(ends.values())


def indexed_load(loader, model, config, target):
    import torch
    from ember.weights.weight_index import IndexedWeights
    from ember.weights.weight_pipeline import WeightPipeline
    from sglang.srt.utils.foundry_adapter import get_foundry_adapter
    global _pending
    rank = torch.cuda.current_device()
    if (type(model).__name__ != 'Qwen3ForCausalLM' or config.quantization is not None or
            not get_foundry_adapter().enabled or os.environ.get('FOUNDRY_MODE') != 'load'
            or torch.distributed.get_rank() != rank or torch.distributed.get_world_size() != 4):
        raise ValueError('expected unquantized Qwen3 TP4 on Foundry LOAD')
    trace(rank, 'bind')
    root = Path(os.environ['SG_PORT_INDEX']) / f'rank_{rank}'
    expected = json.loads(os.environ['SG_PORT_HASHES'])[rank]
    _, (_, _, schema), _, ops = json.loads((root/'weight-index.json').read_bytes())
    size = verify_coverage(schema, ops)
    # For unquantized BF16 this hook requires no contents, as in upstream's
    # prepare_model_for_capture. Retain SGLang's backend-specific postprocessing.
    loader.postprocess_weights(model, target)
    ordered = OrderedParameters(model, schema)
    locations = {k:p.data_ptr() for k,p in ordered.named_parameters()}
    if not all(p.device == torch.device('cuda',rank) for _,p in ordered.named_parameters()):
        raise ValueError('wrong weight device')
    shards = IndexedWeights(root, config.model_path, ordered, rank, 4, expected)
    pipe = WeightPipeline(ordered, shards, native_library=os.environ['SG_PORT_LIB'], read_files=True)
    # The asynchronous submitter inherits PyTorch's thread count at creation.
    prior = torch.get_num_threads()
    torch.set_num_threads(8)
    torch.cuda.current_stream().synchronize()
    pipe.start()
    trace(rank, 'start')
    pipe.start_transfer(rank)
    _pending = rank, pipe, locations, model, size, prior, None
    if os.environ['SG_PORT_STAGE'] == 'indexed':
        wait_weights('loader')
    else:
        def first_forward(module, args):
            wait_weights('early_forward')
        _pending = (*_pending[:-1], model.register_forward_pre_hook(first_forward))


def wait_weights(reason):
    import torch
    global _pending
    if _pending is None:
        return
    rank, pipe, locations, model, size, prior, hook = _pending
    waiting = clock()
    try:
        pipe.finish_transfer()
        m = pipe.metrics
        if size != m['bytes'] or not m.get('file_reads') or m['native_descriptors'] != 707:
            raise ValueError('transfer did not cover all indexed weights')
        if locations != {k:v.data_ptr() for k,v in model.named_parameters()}:
            raise ValueError('storage changed before graph handover')
        trace(rank, 'join', reason=reason, wait_begin=waiting, data_ready=m['data_ready_monotonic'],
              descriptors=m['native_descriptors'], nbytes=m['bytes'], nchunks=m['chunks'])
    finally:
        if hook:
            hook.remove()
        pipe.close()
        torch.set_num_threads(prior)
        _pending = None


def mark(stage):
    import torch
    trace(torch.cuda.current_device(), stage)
