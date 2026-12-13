"""Restore original measured graphs and compare every fixed-prefix logit.

For this experiment only, install as experiments/decode_diagnosis.py in the
isolated snapshot so the existing idle-only worker diagnostic calls this hook.
"""
import argparse,json
from pathlib import Path


def worker_diagnosis(command,rank,graphs,cache,collective,prefill):
    import torch
    from ember.scheduling.scheduler import ChunkPlan,StepPlan,TokenTask
    case=command['case'];tokens=case['tokens'];start=case['start'];page=cache.geometry.block_size
    entry=graphs.entries[1]
    with torch.cuda.stream(collective.stream),torch.inference_mode():
        cache.key.zero_();cache.value.zero_()
        prefix=tuple(tokens[:start+1]);slots=tuple(range(page,page+len(prefix)))
        logits=prefill(ChunkPlan('audit',0,prefix,slots,(),True),(1,2,3,4))
        rows=[logits.float().cpu()]
        for pos in range(start+1,len(tokens)):
            context=tuple(range(page,page+pos+1))
            plan=StepPlan((TokenTask('audit',tokens[pos],pos,context[-1],context,pos+1,False),))
            graphs._fill(entry,plan,track_copy=False);entry.graph.replay()
            rows.append(entry.output[0].float().cpu())
        cache.key.zero_();cache.value.zero_();collective.stream.synchronize()
    return {'rank':rank,'logits':torch.stack(rows).numpy()}


def main():
    import torch
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    root=args.root.resolve();cases=json.loads((root/'oracle/cases.json').read_text())
    reports={}
    for label,archive,fusion in (
        ('legacy',root.parent/'fastpath-gpu-20261204/results/candidate-archive',False),
        ('full',root.parent/'decode-bottlenecks-20261204/results/candidate-archive',True)):
        engine=DistributedEngine(ParallelConfig('/home/kanascale/models/Qwen3-32B',world_size=4,mode='load',
            archive=str(archive),max_batch=64,max_context=64,num_blocks=32,decode_fastpath=True,
            decode_fusion=fusion),log_dir=root/f'restore-{label}-workers')
        try:
            replies=engine._diagnostic('diagnose_decode',case=cases['baseline-load'])
            expected=torch.load(root/f'audit/{label}.pt',weights_only=True)['baseline-load']
            reports[label]={'ranks':[],'capture_calls':[r['cuda_capture_calls'] for r in engine.rank_startup]}
            for r in replies:
                actual=torch.from_numpy(r['logits'])
                error=(actual-expected).abs().max().item()
                reports[label]['ranks'].append({'rank':r['rank'],'maxabs':error,'bitwise_equal':torch.equal(actual,expected)})
                torch.testing.assert_close(actual,expected,atol=0,rtol=0)
            print(label,'all 32 positions x full vocabulary exact on 4 ranks',flush=True)
        finally:engine.close()
        (root/'restore.json').write_text(json.dumps(reports,indent=2))


if __name__=='__main__':main()
