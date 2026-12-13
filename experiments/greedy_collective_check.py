"""TP4 output-only pipeline: full logits vs Torch candidates vs fused candidates."""
import importlib.util
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from ember.distributed.collective import Collective
from ember.execution import greedy_output as fused


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo')
    spec = importlib.util.spec_from_file_location('old_greedy',os.environ['GREEDY_REFERENCE'])
    old = importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    spec = importlib.util.spec_from_file_location('old_collective',os.environ['BASELINE_COLLECTIVE'])
    baseline = importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
    wide = baseline.Collective(dist.group.WORLD,8,gather_capacity=64*151936)
    narrow = Collective(dist.group.WORLD,8,gather_capacity=64*4*4,gather_dtype=torch.float32)
    wide.prepare();narrow.prepare()
    result = []
    try:
        with torch.cuda.stream(wide.stream),torch.inference_mode():
            for rows in (1,64):
                torch.manual_seed(42+rank)
                logits = torch.randn(rows,37984,device='cuda',dtype=torch.bfloat16)

                def full():
                    gathered = wide.all_gather(logits)
                    value = gathered.movedim(0,-2).reshape(rows,151936).contiguous()
                    return value.argmax(-1) if rank==0 else value

                def candidates(module):
                    value = module.local_candidate(logits,rank*37984,151936)
                    return module.select_candidates(narrow.all_gather(value))

                expected = full()
                for name,fn in [('full_logits',full),('torch_candidates',lambda:candidates(old)),
                                ('fused_candidates',lambda:candidates(fused))]:
                    actual = fn();wide.stream.synchronize()
                    if rank==0:assert torch.equal(actual,expected)
                    dist.barrier()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=wide.stream):
                        for _ in range(100):output = fn()
                    graph.replay();wide.stream.synchronize();dist.barrier()
                    start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    start.record();graph.replay();end.record();end.synchronize()
                    times = [None]*4
                    dist.all_gather_object(times,start.elapsed_time(end)*1000/100)
                    result.append({'rows':rows,'path':name,'rank_microseconds_per_call':times,
                                   'calls_in_one_graph':100})
                    graph.reset()
        if rank==0:
            Path(os.environ['GREEDY_COLLECTIVE_RESULT']).write_text(json.dumps({'passed':True,'timings':result},indent=2))
    finally:
        narrow.close();wide.close();dist.destroy_process_group()


if __name__ == '__main__':main()
