"""One TP4 row shape: offset correctness, one timing per mode, and a trace."""
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys
import time


def worker(rank, rendezvous, out):
    import torch
    import torch.distributed as dist
    from ember.distributed.collective import Collective
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=90))
    c = Collective(dist.group.WORLD, 129*5120, fastpath=True,
                     prefill_borrow_reduce_output=True, prefill_tp_pipeline=True)
    c.prepare()
    result = {'rank':rank, 'shape':[128,6400,5120]}
    try:
        torch.manual_seed(100+rank)
        # Small exact products expose incorrect offsets/rank synchronization.
        x = torch.randint(-2,3,(129,6400),device='cuda').to(torch.bfloat16)/32
        w = torch.randint(-2,3,(5120,6400),device='cuda').to(torch.bfloat16)/32
        torch.cuda.synchronize()
        with torch.cuda.stream(c.stream), torch.inference_mode():
            with c.prefill_scope():
                c.pipeline_active = False
                expected = c.linear_reduce(x,w).clone()
                c.pipeline_active = True
                actual = c.linear_reduce(x,w).clone()
                c.stream.synchronize()
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                for mode in ('serial','pipeline'):
                    c.pipeline_active = mode == 'pipeline'
                    for _ in range(3): c.linear_reduce(x[:128],w)
                    c.stream.synchronize();dist.barrier()
                    begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start=time.monotonic();begin.record(c.stream)
                    for _ in range(16): c.linear_reduce(x[:128],w)
                    end.record(c.stream);end.synchronize()
                    result[mode] = {'gpu_ms_per_call':begin.elapsed_time(end)/16,
                                   'wall_ms_per_call':(time.monotonic()-start)*1000/16}
                # Timing is complete before this diagnostic trace.
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
                    c.linear_reduce(x[:128],w)
                    c.stream.synchronize()
                prof.export_chrome_trace(str(Path(out)/f'rank-{rank}-trace.json'))
        result['passed']=True
    finally:
        c.close();dist.destroy_process_group()
        (Path(out)/f'rank-{rank}.json').write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    import torch.multiprocessing as mp
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    mp.spawn(worker,args=(f'tcp://127.0.0.1:{port}',str(out)),nprocs=4,join=True)
