"""One model/config: validate caller-output binding and SAVE/LOAD, without benchmarking."""
import argparse
import json
from pathlib import Path
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--mode',choices=('save','load'),required=True)
    p.add_argument('--fixture',type=Path,required=True)
    args=p.parse_args();out=args.root/args.mode;out.mkdir(parents=True)
    engine=None;result={'passed':False,'mode':args.mode,'benchmark':False}
    try:
        cfg=ParallelConfig('/home/kanascale/models/Qwen3-32B',world_size=4,mode=args.mode,
            archive=str(args.root/'archive'),max_batch=64,max_context=4096,
            block_size=16,num_blocks=4097,auto_kv_capacity=True,decode_fastpath=True,
            elastic_kv=True,device_memory_budget_mib=24576,operator_resources=True)
        engine=DistributedEngine(cfg,log_dir=out/'workers')
        result.update(configuration=cfg.compatibility(),rank_startup=engine.rank_startup)
        result['before']=engine._diagnostic('operator_resources_check',poison=True)
        assert all(r['outputs']==385 and r['poisoned'] for r in result['before'])
        if args.mode=='load':
            assert all(r['capture_calls']==r['cuda_capture_calls']==0 for r in engine.rank_startup)
            assert engine.memory_budget['kv_group_limit']>=240
            engine.scheduler.configure_budget(engine._kv_residency,240)
            engine.tokenizer.eos_token_id=None
            fixture=json.loads(args.fixture.read_text())
            prompts=[engine.tokenizer.decode(ids) for ids in fixture['input_ids']]
            assert [engine.tokenizer.encode(p) for p in prompts]==fixture['input_ids']
            tokens=[r['token_ids'] for r in engine.generate_many(prompts,32)]
            assert tokens==fixture['cold']['tokens']
            result.update(tokens=tokens,fixture_output_exact=True)
        result['graph_checks']=engine.validate_graphs()
        assert all(len(r['graphs'])==7 for r in result['graph_checks'])
        result['after']=engine._diagnostic('operator_resources_check',poison=False)
        assert [r['addresses'] for r in result['before']]==[r['addresses'] for r in result['after']]
        result['passed']=True
    finally:
        if engine is not None:engine.close()
        (out/'summary.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
