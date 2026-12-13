"""One C64 cold-fill/revisit workload, followed by bounded partial KV reclamation."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

from compare_current_stock_api import memory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--mode',choices=('save','load'),required=True)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--physical-group-limit',type=int)
    parser.add_argument('--validate-graphs',action='store_true')
    args=parser.parse_args();out=args.root/f'ember-{args.mode}';out.mkdir(parents=True)
    candidate=args.root.name=='candidate';engine=None
    result={'passed':False,'candidate':candidate,'mode':args.mode}
    try:
        from ember.distributed.engine import DistributedEngine
        from ember.distributed.config import ParallelConfig
        extra={'device_memory_budget_mib':24576} if candidate else {}
        cfg=ParallelConfig('/home/kanascale/models/Qwen3-32B',world_size=4,mode=args.mode,
            archive=str(args.root/'ember-archive'),max_batch=64,max_context=4096,
            block_size=16,num_blocks=4097,auto_kv_capacity=True,decode_fastpath=True,
            elastic_kv=True,**extra)
        start=time.monotonic();engine=DistributedEngine(cfg,log_dir=out/'workers')
        result['api_startup_seconds']=time.monotonic()-start
        (out/'ready.json').write_text(json.dumps({'ready_monotonic':time.monotonic()}))
        result['rank_startup']=engine.rank_startup;result['configuration']=cfg.compatibility()
        result['num_blocks']=engine.num_blocks
        if args.physical_group_limit is not None:
            limit=args.physical_group_limit
            assert 0 < limit <= engine.memory_budget['kv_group_limit']
            engine.scheduler.configure_budget(engine._kv_residency,limit)
            engine.memory_budget['kv_group_limit']=limit
            engine.memory_budget['kv_budget_bytes']=limit*engine.rank_startup[0]['kv_residency']['group_bytes']
            result['physical_group_limit']=limit
        if args.validate_graphs:
            result['graph_checks']=engine.validate_graphs()
        assert engine.num_blocks==(16385 if candidate else 4993)
        if args.mode=='load':assert all(r['capture_calls']==r['cuda_capture_calls']==0 for r in engine.rank_startup)
        engine.tokenizer.eos_token_id=None
        prompts=[];inputs=[];firsts=set()
        body='The city has a library, a river, and a railway station. '*500
        for token in range(1000,5000):
            prefix=engine.tokenizer.decode([token])
            if not prefix.isalpha() or len(prefix)<3:continue
            ids=engine.tokenizer.encode(prefix+'. '+body)[:2048]
            if ids[0] in firsts:continue
            prompt=engine.tokenizer.decode(ids)
            assert engine.tokenizer.encode(prompt)==ids and len(ids)==2048
            prompts.append(prompt);inputs.append(ids);firsts.add(ids[0])
            if len(prompts)==64:break
        assert len(prompts)==64
        result['input_ids']=inputs
        def generate(batch):
            tokens=[r['token_ids'] for r in engine.generate_many(batch,32)]
            assert len(tokens)==len(batch) and all(len(t)==32 for t in tokens)
            return tokens
        generate(prompts[:1]);engine.trim_kv_cache()
        counters={'prefill_tokens':0,'prefill_calls':0}
        original=engine.scheduler.plan_iteration
        def plan(**kw):
            p=original(**kw)
            counters['prefill_tokens']+=sum(len(c.token_ids) for c in p.prefills)
            counters['prefill_calls']+=bool(p.prefills)
            return p
        engine.scheduler.plan_iteration=plan
        for phase in ('cold','revisit'):
            before=dict(counters);stats=engine.execution_stats()
            started=time.monotonic();tokens=generate(prompts);elapsed=time.monotonic()-started
            row={'tokens':tokens,'seconds':elapsed,'tokens_per_second':64*32/elapsed,
                 'counters':{k:counters[k]-before[k] for k in counters},'memory_mib':memory(),
                 'kv':engine.kv_memory()}
            row['execution']={k:engine.execution_stats().get(k,0)-stats.get(k,0)
                for k in ('prefix_hit_tokens','kv_preemptions','admission_deferrals','reclaimed_kv_groups')}
            result[phase]=row
        assert result['cold']['tokens']==result['revisit']['tokens']
        if candidate:
            result['memory_budget']=engine.memory_budget
            assert result['cold']['execution']['admission_deferrals']>0
            assert result['cold']['execution']['kv_preemptions']==result['revisit']['execution']['kv_preemptions']==0
            assert all(x['kv_residency']['peak_resident_bytes']<=engine.memory_budget['kv_budget_bytes']
                       for x in result['revisit']['kv'])
            sys.setrecursionlimit(10000)
            target_groups=1024*1024**2//engine.rank_startup[0]['kv_residency']['group_bytes']
            result['reclaim_simulation']={}
            for policy in ('group','lru'):
                cache=copy.deepcopy(engine.scheduler.prefix);before=cache.evictions
                started=time.monotonic()
                if policy=='group':cache.reclaim_to_groups(target_groups)
                else:
                    while cache.allocator._free.live_groups>target_groups and cache.evict_one():pass
                result['reclaim_simulation'][policy]={'evicted_nodes':cache.evictions-before,
                    'remaining_groups':cache.allocator._free.live_groups,'seconds':time.monotonic()-started}
            result['partial_trim']=engine.trim_kv_cache(target_mib=1024)
            result['partial_memory_mib']=memory()
            assert all(x['kv_residency']['resident_bytes']<=1024*1024**2 for x in result['partial_trim'])
            result['regrow_tokens']=generate(prompts[-1:])
            assert result['regrow_tokens'][0]==result['revisit']['tokens'][-1]
        result['trimmed']=engine.trim_kv_cache();result['trimmed_memory_mib']=memory()
        assert all(x['kv_residency']['mapped_groups']==[0] for x in result['trimmed'])
        if args.reference:
            previous=json.loads(args.reference.read_text())
            assert inputs==previous['input_ids']
            for phase in ('cold','revisit'):assert result[phase]['tokens']==previous[phase]['tokens']
        result['passed']=True
    finally:
        if engine is not None:engine.close()
        (out/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
