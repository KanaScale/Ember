"""Qwen3-32B TP4: one long-context resident-versus-elastic KV comparison."""
import argparse
import json
from pathlib import Path
import subprocess
import time


def memory():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used',
        '--format=csv,noheader,nounits'],text=True)
    return {index.strip():int(value) for index,value in (row.split(',') for row in rows.splitlines())
            if index.strip() in ('4','5','6','7')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--model',required=True)
    parser.add_argument('--mode',choices=('save','load'),required=True)
    parser.add_argument('--elastic',action='store_true')
    parser.add_argument('--baseline',type=Path)
    args=parser.parse_args()
    output=args.root/args.mode;output.mkdir(parents=True)
    result={'passed':False,'elastic':args.elastic,'mode':args.mode}
    engine=None
    try:
        from ember.distributed.config import ParallelConfig
        from ember.distributed.engine import DistributedEngine
        config=ParallelConfig(args.model,world_size=4,mode=args.mode,archive=str(args.root/'archive'),
            max_batch=64,max_context=4096,block_size=16,num_blocks=4097,
            auto_kv_capacity=True,decode_fastpath=True,elastic_kv=args.elastic)
        started=time.monotonic()
        engine=DistributedEngine(config,log_dir=output/'workers')
        result['api_startup_seconds']=time.monotonic()-started
        result['ready_monotonic']=time.monotonic()
        (output/'ready.json').write_text(json.dumps({'ready_monotonic':result['ready_monotonic']}))
        result['rank_startup']=engine.rank_startup
        result['configuration']=config.compatibility()
        assert engine.num_blocks==4993
        if args.mode=='load':
            assert all(r['capture_calls']==r['cuda_capture_calls']==0 for r in engine.rank_startup)
        engine.tokenizer.eos_token_id=None
        text='Summarize the following passage. '+('The city has a library, a river, and a railway station. '*500)
        full=engine.tokenizer.encode(text,add_special_tokens=True)
        prompt=engine.tokenizer.decode(full[:2048])
        prompt_ids=engine.tokenizer.encode(prompt,add_special_tokens=True)
        assert len(prompt_ids)==2048
        result['input_tokens']=2048
        result['graphs']=engine.validate_graphs()
        engine._diagnostic('resource_audit',poison=True)
        assert engine.validate_graphs()==result['graphs']
        # Exercise the declared context bound as a controlled, forced-token prefill.
        result['teacher_logits']=engine.teacher_logits(full[:4096],prefill_chunk_size=128)[0]['logits']
        result['idle']=engine.trim_kv_cache()
        result['idle_memory_mib']=memory()
        def generate():return [r['token_ids'] for r in engine.generate_many([prompt]*4,32)]
        result['warmup_tokens']=generate()
        assert len(result['warmup_tokens'])==4 and all(len(t)==32 for t in result['warmup_tokens'])
        result['after_warmup']=engine.kv_memory()
        result['warmup_trim']=engine.trim_kv_cache()
        result['before_request_memory_mib']=memory()
        if args.mode=='load':
            started=time.monotonic()
            result['tokens']=generate()
            result['generation_seconds']=time.monotonic()-started
            result['tokens_per_second']=128/result['generation_seconds']
            assert result['tokens']==result['warmup_tokens']
        result['after_request']=engine.kv_memory()
        result['after_request_memory_mib']=memory()
        result['trimmed']=engine.trim_kv_cache()
        result['trimmed_memory_mib']=memory()
        # Reuse graphs after unmap/remap and expose a compact output reference.
        result['regrown_tokens']=[r['token_ids'] for r in engine.generate_many(['What is a library?'],8)]
        result['regrown']=engine.kv_memory()
        result['final_trim']=engine.trim_kv_cache()
        if args.elastic:
            for rank in result['trimmed']:
                residency=rank['kv_residency']
                assert residency['mapped_groups']==[0]
                assert residency['commits']>1 and residency['releases']>0
        paths=[]
        if args.baseline:paths.append(args.baseline)
        if args.mode=='load':paths.append(args.root/'save/summary.json')
        for path in paths:
            previous=json.loads(path.read_text())
            for key in ('graphs','teacher_logits','warmup_tokens','regrown_tokens'):
                assert result[key]==previous[key],key
        result['passed']=True
    finally:
        if engine is not None:engine.close()
        (output/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
