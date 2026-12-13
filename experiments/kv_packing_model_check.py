"""One retained-prefix workload: sixteen distinct waves, four matching requests per wave."""
import argparse
import json
from pathlib import Path
import time

from compare_current_stock_api import memory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--mode',choices=('save','load'),required=True)
    parser.add_argument('--reference',type=Path)
    args=parser.parse_args()
    out=args.root/f'ember-{args.mode}';out.mkdir(parents=True)
    result={'passed':False,'mode':args.mode};engine=None
    try:
        from ember.distributed.engine import DistributedEngine
        from ember.distributed.config import ParallelConfig
        config=ParallelConfig('/home/kanascale/models/Qwen3-32B',world_size=4,mode=args.mode,
            archive=str(args.root/'ember-archive'),max_batch=64,max_context=4096,block_size=16,
            num_blocks=4097,auto_kv_capacity=True,decode_fastpath=True,elastic_kv=True)
        started=time.monotonic();engine=DistributedEngine(config,log_dir=out/'workers')
        result['api_startup_seconds']=time.monotonic()-started
        (out/'ready.json').write_text(json.dumps({'ready_monotonic':time.monotonic()}))
        result['rank_startup']=engine.rank_startup
        result['configuration']=config.compatibility()
        assert engine.num_blocks==4993
        if args.mode=='load':assert all(r['capture_calls']==r['cuda_capture_calls']==0 for r in engine.rank_startup)
        engine.tokenizer.eos_token_id=None
        names='Alpha Beta Gamma Delta Epsilon Zeta Eta Theta Iota Kappa Lambda Mu Nu Xi Omicron Pi'.split()
        prompts=[];inputs=[]
        for name in names:
            ids=engine.tokenizer.encode(name+'. '+('The city has a library, a river, and a railway station. '*500))[:2048]
            prompt=engine.tokenizer.decode(ids)
            assert engine.tokenizer.encode(prompt)==ids and len(ids)==2048
            prompts.append(prompt);inputs.append(ids)
        assert len({ids[0] for ids in inputs})==16
        result['input_ids']=inputs
        def generate(prompt):
            responses=engine.generate_many([prompt]*4,32)
            tokens=[r['token_ids'] for r in responses]
            assert len(tokens)==4 and all(len(t)==32 for t in tokens)
            return tokens
        generate(prompts[0]);engine.trim_kv_cache()
        before=engine.execution_stats()
        evictions=engine.scheduler.prefix.evictions
        waves=[]
        for i,prompt in enumerate(prompts):
            started=time.monotonic();tokens=generate(prompt);elapsed=time.monotonic()-started
            waves.append({'wave':i,'tokens':tokens,'seconds':elapsed,'kv':engine.kv_memory()})
        result['waves']=waves
        result['after_memory_mib']=memory()
        result['after_stats']={k:engine.execution_stats()[k]-before[k]
            for k in ('kv_preemptions','prefix_hits','prefix_hit_tokens','cow_copies')}
        result['cache_evictions']=engine.scheduler.prefix.evictions-evictions
        result['cached_live_pages']=sum(n>0 for n in engine.scheduler.blocks.references)
        result['generation_seconds']=sum(w['seconds'] for w in waves)
        result['tokens_per_second']=16*4*32/result['generation_seconds']
        hits=engine.scheduler.prefix.hit_tokens
        result['revisit_tokens']=[generate(prompts[i]) for i in (0,15)]
        assert result['revisit_tokens']==[waves[i]['tokens'] for i in (0,15)]
        result['revisit_hit_tokens']=engine.scheduler.prefix.hit_tokens-hits
        assert result['revisit_hit_tokens']==2*4*2047
        assert result['cache_evictions']==result['after_stats']['kv_preemptions']==0
        result['trimmed']=engine.trim_kv_cache();result['trimmed_memory_mib']=memory()
        assert all(r['kv_residency']['mapped_groups']==[0] for r in result['trimmed'])
        if args.reference:
            previous=json.loads(args.reference.read_text())
            assert inputs==previous['input_ids']
            assert [w['tokens'] for w in waves]==[w['tokens'] for w in previous['waves']]
            assert result['revisit_tokens']==previous['revisit_tokens']
        result['passed']=True
    finally:
        if engine is not None:engine.close()
        (out/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
