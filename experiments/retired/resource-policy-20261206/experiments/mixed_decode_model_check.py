"""One old/current Qwen workload with identical reclaimed prefixes and KV limits."""
import argparse
import json
from pathlib import Path
import statistics
import time

from compare_current_stock_api import memory


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--mode',choices=('save','load'),required=True);p.add_argument('--reference',type=Path)
    args=p.parse_args();out=args.root/f'ember-{args.mode}';out.mkdir(parents=True)
    result={'passed':False,'candidate':args.root.name=='candidate'};engine=None
    try:
        from ember.tp_engine import TensorParallelEngine
        from ember.tp_contract import TPConfig
        expected=json.loads((args.root.parent.parent/'memory-budget-20261206/candidate/ember-load/summary.json').read_text())
        cfg=TPConfig('/home/kanascale/models/Qwen3-32B',world_size=4,mode=args.mode,
            archive=str(args.root/'ember-archive'),max_batch=64,max_context=4096,
            block_size=16,num_blocks=4097,auto_kv_capacity=True,decode_fastpath=True,
            elastic_kv=True,device_memory_budget_mib=24576)
        start=time.monotonic();engine=TensorParallelEngine(cfg,log_dir=out/'workers',profile=True)
        result['api_startup_seconds']=time.monotonic()-start
        (out/'ready.json').write_text(json.dumps({'ready_monotonic':time.monotonic()}))
        result['rank_startup']=engine.rank_startup;result['configuration']=cfg.compatibility()
        if args.mode=='load':assert all(r['capture_calls']==r['cuda_capture_calls']==0 for r in engine.rank_startup)
        result['prepared_budget']=engine.memory_budget.copy()
        assert engine.memory_budget['kv_group_limit']>=240
        engine.scheduler.configure_budget(engine._kv_residency,240)
        engine.memory_budget.update(kv_group_limit=240,kv_budget_bytes=240*32*1024**2)
        engine.tokenizer.eos_token_id=None
        inputs=expected['input_ids'];prompts=[engine.tokenizer.decode(x) for x in inputs]
        assert [engine.tokenizer.encode(x) for x in prompts]==inputs
        def generate(batch):return [r['token_ids'] for r in engine.generate_many(batch,32)]
        generate(prompts[:1]);engine.trim_kv_cache()
        result['fill']={}
        for phase in ('cold','revisit'):
            start=time.monotonic();tokens=generate(prompts)
            result['fill'][phase]={'seconds':time.monotonic()-start,'tokens':tokens}
            assert tokens==expected[phase]['tokens'],phase
        result['trimmed']=engine.trim_kv_cache(target_mib=1024)
        result['trimmed_memory_mib']=memory()
        assert all(r['kv_residency']['resident_bytes']==1024*1024**2 for r in result['trimmed'])
        result['retained_hit_tokens']=sum(engine.scheduler.prefix.match(x,record=False)[0] for x in inputs)
        assert result['retained_hit_tokens']==9168
        counters={'prefill_tokens':0,'planned_decode_tokens':0,'planned_decode_batches':0}
        original_plan=engine.scheduler.plan_iteration
        def plan(**kw):
            value=original_plan(**kw)
            counters['prefill_tokens']+=sum(len(c.token_ids) for c in value.prefills)
            counters['planned_decode_tokens']+=len(value.decode.tasks)
            counters['planned_decode_batches']+=bool(value.decode.tasks)
            return value
        engine.scheduler.plan_iteration=plan
        rpc_stats={};original_rpc=engine._rpc
        def rpc(op,**kw):
            start=time.monotonic();value=original_rpc(op,**kw);elapsed=time.monotonic()-start
            row=rpc_stats.setdefault(op,{'calls':0,'seconds':0});row['calls']+=1;row['seconds']+=elapsed
            if op=='execute':
                histogram=row.setdefault('batch_sizes',{});n=len(kw['plan'].tasks)
                histogram[n]=histogram.get(n,0)+1
            return value
        engine._rpc=rpc
        before=engine.execution_stats();metric_start=len(engine.completed_metrics)
        start=time.monotonic();tokens=generate(prompts);elapsed=time.monotonic()-start
        after=engine.execution_stats();metrics=engine.completed_metrics[metric_start:]
        intervals=[x for r in metrics for x in r['token_intervals_seconds']]
        result['post_trim']={'seconds':elapsed,'tokens_per_second':2048/elapsed,**counters,
            'prefix_hit_tokens':after['prefix_hit_tokens']-before['prefix_hit_tokens'],
            'preemptions':after['kv_preemptions']-before['kv_preemptions'],
            'mixed_decode_batches':after.get('mixed_decode_batches',0)-before.get('mixed_decode_batches',0),
            'mixed_decode_tokens':after.get('mixed_decode_tokens',0)-before.get('mixed_decode_tokens',0),
            'rpc':dict(rpc_stats),'mean_ttft_seconds':statistics.mean(r['ttft_seconds'] for r in metrics),
            'mean_tpot_seconds':statistics.mean(intervals),'max_token_interval_seconds':max(intervals),'tokens':tokens}
        result['request_metrics']=metrics
        assert tokens==expected['cold']['tokens']
        assert counters['prefill_tokens']==121904 and counters['planned_decode_tokens']==1984
        assert result['post_trim']['preemptions']==0
        if result['candidate']:assert result['post_trim']['mixed_decode_batches']>0
        result['final_kv']=engine.kv_memory();result['final_memory_mib']=memory()
        assert all(x['kv_residency']['peak_resident_bytes']<=240*32*1024**2 for x in result['final_kv'])
        if args.reference:
            previous=json.loads(args.reference.read_text());assert tokens==previous['post_trim']['tokens']
        result['passed']=True
    finally:
        if engine is not None:engine.close()
        (out/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
