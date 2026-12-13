"""One GPU correctness check and one timing window per output reduction case."""
import argparse
import importlib.util
import json
from pathlib import Path
import torch

from ember.execution.greedy_output import local_candidate, select_candidates
from ember.models.tp_fastpath import vocab_partition_width


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location('old_greedy', args.reference)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    torch.manual_seed(42)
    checks = []
    for dtype, vocab, world in [(torch.bfloat16,151936,4), (torch.bfloat16,19,4),
                                (torch.float32,53,2), (torch.bfloat16,1,4)]:
        width = vocab_partition_width(vocab,world)
        full = torch.full((6,width*world),float('nan'),device='cuda',dtype=dtype)
        full[:,:vocab] = torch.randn(6,vocab,device='cuda',dtype=dtype)
        full[0,:vocab] = float('-inf')
        full[1,0] = full[1,vocab-1] = float('inf')
        full[2,0] = full[2,vocab-1] = float('nan')
        full[3,:vocab] = 0
        full[4,vocab-1] = 100
        candidates = []
        for rank in range(world):
            local = full[:,rank*width:(rank+1)*width]
            got = local_candidate(local,rank*width,vocab)
            expected = old.local_candidate(local,rank*width,vocab)
            torch.testing.assert_close(got,expected,rtol=0,atol=0,equal_nan=True)
            candidates.append(got)
        ids = select_candidates(torch.stack(candidates))
        assert torch.equal(ids,full[:,:vocab].argmax(-1))
        checks.append({'dtype':str(dtype),'vocab':vocab,'world':world,'passed':True})

    timings = []
    for rows in (1,64):
        local = torch.randn(rows,37984,device='cuda',dtype=torch.bfloat16)
        candidates = torch.stack([old.local_candidate(local,r*37984,151936) for r in range(4)])
        for stage in ('local','select'):
            for name,module in [('torch',old),('fused',__import__('ember.execution.greedy_output',fromlist=['']))]:
                fn = (lambda:module.local_candidate(local,0,151936)) if stage=='local' else (lambda:module.select_candidates(candidates))
                # Warm once, then capture the isolated reduction; replay has no Python launch gaps.
                fn();torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(100): output = fn()
                graph.replay();torch.cuda.synchronize()
                begin,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record()
                graph.replay()
                end.record();end.synchronize()
                timings.append({'rows':rows,'stage':stage,'implementation':name,
                    'microseconds_per_call':begin.elapsed_time(end)*1000/100,'calls_in_one_graph':100})
    args.out.write_text(json.dumps({'passed':True,'checks':checks,'timings':timings},indent=2))
    print(args.out.read_text(),flush=True)


if __name__ == '__main__': main()
