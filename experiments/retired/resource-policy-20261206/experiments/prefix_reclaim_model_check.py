"""One equal-capacity LRU/current trim and post-trim Qwen workload per SAVE/LOAD."""
import argparse
import json
from pathlib import Path
import sys
import time

from compare_current_stock_api import memory
from prefix_reclaim_replay import compare_cache, previous_classes


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--mode',choices=('save','load'),required=True);p.add_argument('--reference',type=Path)
    args=p.parse_args();out=args.root/f'ember-{args.mode}';out.mkdir(parents=True)
    result={'passed':False,'policy':'current' if args.root.name=='candidate' else 'lru'};engine=None
    try:
        from ember.tp_engine import TensorParallelEngine
        from ember.tp_contract import TPConfig
        old_root=args.root.parent.parent/'memory-budget-20261206'
        expected=json.loads((old_root/'candidate/ember-load/summary.json').read_text())
        cfg=TPConfig('/home/kanascale/models/Qwen3-32B',world_size=4,mode=args.mode,
            archive=str(args.root/'ember-archive'),max_batch=64,max_context=4096,
            block_size=16,num_blocks=4097,auto_kv_capacity=True,decode_fastpath=True,
            elastic_kv=True,device_memory_budget_mib=24576)
        started=time.monotonic();engine=TensorParallelEngine(cfg,log_dir=out/'workers')
        result['api_startup_seconds']=time.monotonic()-started
        (out/'ready.json').write_text(json.dumps({'ready_monotonic':time.monotonic()}))
        result['rank_startup']=engine.rank_startup;result['configuration']=cfg.compatibility()
        if args.mode=='load':assert all(r['capture_calls']==r['cuda_capture_calls']==0 for r in engine.rank_startup)
        result['prepared_budget']=engine.memory_budget.copy()
        # Same physical capacity in all four runs, independent of SAVE/LOAD preparation footprint.
        assert engine.memory_budget['kv_group_limit']>=240
        engine.scheduler.configure_budget(engine._kv_residency,240)
        engine.memory_budget.update(kv_group_limit=240,kv_budget_bytes=240*32*1024**2)
        engine.tokenizer.eos_token_id=None
        inputs=expected['input_ids'];prompts=[engine.tokenizer.decode(x) for x in inputs]
        assert [engine.tokenizer.encode(x) for x in prompts]==inputs
        def generate(batch):
            return [r['token_ids'] for r in engine.generate_many(batch,32)]
        generate(prompts[:1]);engine.trim_kv_cache()
        for phase in ('cold','revisit'):
            tokens=generate(prompts)
            assert tokens==expected[phase]['tokens'],phase
        result['before']=engine.kv_memory();result['before_memory_mib']=memory()
        sys.setrecursionlimit(10000)
        old_cache,_=previous_classes(old_root.parent/'memory-budget-source-v3-20261206.tar.gz')
        result['same_snapshot']=compare_cache(engine.scheduler.prefix,inputs,old_cache)
        cache=engine.scheduler.prefix;original=cache.reclaim_to_groups
        if result['policy']=='lru':
            def lru(target):
                while cache.allocator._free.live_groups>target and cache.evict_one():pass
            cache.reclaim_to_groups=lru
        start=time.monotonic();result['trimmed']=engine.trim_kv_cache(target_mib=1024)
        result['trim_seconds']=time.monotonic()-start
        cache.reclaim_to_groups=original
        result['trimmed_memory_mib']=memory()
        assert all(r['kv_residency']['resident_bytes']<=1024*1024**2 for r in result['trimmed'])
        result['retained_hit_tokens']=sum(cache.match(x,record=False)[0] for x in inputs)
        prefill=0;original_plan=engine.scheduler.plan_iteration
        def plan(**kw):
            nonlocal prefill
            value=original_plan(**kw);prefill+=sum(len(c.token_ids) for c in value.prefills)
            return value
        engine.scheduler.plan_iteration=plan
        before=engine.execution_stats();start=time.monotonic();tokens=generate(prompts);elapsed=time.monotonic()-start
        result['post_trim']={'seconds':elapsed,'tokens_per_second':2048/elapsed,'prefill_tokens':prefill,
            'prefix_hit_tokens':engine.execution_stats()['prefix_hit_tokens']-before['prefix_hit_tokens'],
            'preemptions':engine.execution_stats()['kv_preemptions']-before['kv_preemptions'],'tokens':tokens}
        assert tokens==expected['cold']['tokens']
        assert result['post_trim']['preemptions']==0
        result['final_kv']=engine.kv_memory()
        assert all(x['kv_residency']['peak_resident_bytes']<=240*32*1024**2 for x in result['final_kv'])
        if args.reference:
            previous=json.loads(args.reference.read_text())
            assert tokens==previous['post_trim']['tokens']
            assert prefill==previous['post_trim']['prefill_tokens']
        result['passed']=True
    finally:
        if engine is not None:engine.close()
        (out/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
