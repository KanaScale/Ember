"""Prepare the shared-workspace archive and verify full outputs before LOAD timing."""
import json
from pathlib import Path
import sys
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine

root=Path(sys.argv[1]);root.mkdir()
runs=root.parent.parent
engine=None
result={'passed':False}
try:
    config=ParallelConfig('/home/kanascale/models/Qwen3-32B',world_size=4,mode='save',
        archive=str(root/'archive'),max_batch=64,max_context=4096,
        block_size=16,num_blocks=4097,auto_kv_capacity=True,decode_fastpath=True,
        elastic_kv=True,device_memory_budget_mib=24576,operator_resources=True,shared_blas_workspace=True)
    engine=DistributedEngine(config,log_dir=root/'workers')
    result['rank_startup']=engine.rank_startup
    result['ready']=engine._diagnostic('blas_audit',label='ready')
    for rank in result['ready']:
        snap=rank['history'][-1]
        active=[w for w in snap['workspaces'] if w['stream']==snap['worker_stream']]
        assert len(active)==1 and active[0]['bytes']==32*2**20
        assert active[0]['address']==snap['attention_addresses']['blas.float']
        assert set(snap['attention_addresses'].values())=={active[0]['address']}
        assert active[0]['segments'][0]['total_size']==128*2**20
    assert engine.memory_budget['kv_group_limit']>=240
    engine.scheduler.configure_budget(engine._kv_residency,240)
    fixture=json.loads((runs/'graph-memory-20261206/candidate/candidate/ember-load/summary.json').read_text())
    prompts=[engine.tokenizer.decode(x) for x in fixture['input_ids']]
    assert [engine.tokenizer.encode(p) for p in prompts]==fixture['input_ids']
    engine.tokenizer.eos_token_id=None
    result['tokens']=[r['token_ids'] for r in engine.generate_many(prompts,32)]
    assert result['tokens']==fixture['cold']['tokens']
    result['graph_checks']=engine.validate_graphs()
    result['after_request']=engine._diagnostic('blas_audit',label='after_request')
    assert all(len(r['graphs'])==7 for r in result['graph_checks'])
    result['passed']=True
finally:
    try:
        if engine is not None:engine.close()
    finally:
        (root/'summary.json').write_text(json.dumps(result,indent=2))
