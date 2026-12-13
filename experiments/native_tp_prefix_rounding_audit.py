"""Trace actual coordinator requests and audit every sampled position against FP32."""
import argparse
import json
import os
from pathlib import Path

TRACE_EVENTS = []


def flush_worker_trace(rank):
    if rank == 0:
        import torch
        torch.save(TRACE_EVENTS,Path(os.environ['EMBER_TRACE_OUTPUT'])/'trace.pt')


def install_worker_trace(rank):
    if rank != 0:
        return
    import torch
    from ember.graphs.graph_manager import GraphManager
    from ember.execution.execution_plan import PrefillExecutionPlan
    events = TRACE_EVENTS
    execute, batch = GraphManager.execute, PrefillExecutionPlan.batch
    def traced_execute(self, plan, **kwargs):
        result = execute(self,plan,**kwargs)
        if plan.tasks:
            entry=self.entries[1 << (len(plan.tasks)-1).bit_length()]
            with torch.cuda.stream(self.capture_stream):
                logits=entry.output.float().cpu()
            for row,task in enumerate(plan.tasks):
                if task.sample:
                    events.append(dict(request=task.request_id,position=task.position,logits=logits[row].clone()))
        return result
    def traced_batch(self,chunks,tables,**kwargs):
        result=batch(self,chunks,tables,**kwargs)
        if result is not None:
            with torch.cuda.stream(self.stream):
                logits=result.float().cpu()
            for row,chunk in enumerate(c for c in chunks if c.sample):
                events.append(dict(request=chunk.request_id,position=chunk.start+len(chunk.token_ids)-1,
                                   logits=logits[row].clone()))
        return result
    GraphManager.execute,PrefillExecutionPlan.batch=traced_execute,traced_batch


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--archive',required=True)
    p.add_argument('--oracle',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir()
    os.environ['EMBER_TRACE_OUTPUT']=str(args.output)
    from ember.distributed.engine import DistributedEngine
    from ember.distributed.config import ParallelConfig
    fixture=json.loads((args.oracle/'fixtures.json').read_text())
    engine=DistributedEngine(ParallelConfig(args.model,world_size=4,mode='load',archive=args.archive,
        max_batch=16,max_context=64,num_blocks=40,decode_fastpath=True),log_dir=args.output/'workers')
    engine.tokenizer.eos_token_id=None
    requests=[]
    def collect(prompts,count,name):
        rows=engine.generate_many(prompts,count)
        for prompt,row in zip(prompts,rows):
            requests.append(dict(**row,prompt=prompt,group=name))
        return rows
    try:
        collect(fixture['prompts'][:1],32,'cold')
        collect(fixture['prompts'],8,'mixed')
        collect(fixture['prompts'][:1]*16,32,'pressure')
        collect(fixture['prompts'][:1],32,'recycled')
        stats=engine.execution_stats()
    finally:
        engine.close()
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from experiments.native_tp_llama_acceptance import precision,write
    trace=torch.load(args.output/'trace.pt',weights_only=True)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    torch.backends.cuda.matmul.allow_tf32=False
    model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.float32,
        attn_implementation='eager',local_files_only=True).eval().cuda()
    reports,oracles={},{}
    with torch.inference_mode():
        for request in requests:
            ids=tokenizer.encode(request['prompt'])
            targets=request['token_ids']
            x=torch.tensor([ids+targets[:-1]],device='cuda')
            expected=model(x,use_cache=False).logits[0,len(ids)-1:].float().cpu()
            events=[e for e in trace if e['request']==request['request_id']]
            assert len(events)==len(targets)
            assert [e['position'] for e in events]==list(range(len(ids)-1,len(ids)+len(targets)-1))
            actual=torch.stack([e['logits'] for e in events])
            assert actual.argmax(-1).tolist()==targets
            metric=precision(actual,expected)
            reports[request['request_id']]=dict(group=request['group'],**metric)
            oracles[request['request_id']]=expected
    torch.save(oracles,args.output/'free-oracles.pt')
    cold,recycled=requests[0],requests[-1]
    step=next(i for i,(a,b) in enumerate(zip(cold['token_ids'],recycled['token_ids'])) if a!=b)
    a,b=cold['token_ids'][step],recycled['token_ids'][step]
    forks={}
    for r in (cold,recycled):
        actual=[e for e in trace if e['request']==r['request_id']][step]['logits']
        expected=oracles[r['request_id']][step]
        forks[r['group']]=dict(tokens=[a,b],bf16_scores=actual[[a,b]].tolist(),
                              fp32_scores=expected[[a,b]].tolist(),precision=precision(actual,expected))
    result=dict(requests=requests,precision=reports,fork_step=step,fork=forks,
                stats=stats,passed=all(r['nrmse']<=0.02 and r['max_abs']<=1.0 for r in reports.values()))
    write(args.output/'summary.json',result)
    assert result['passed']


if __name__=='__main__':
    main()
