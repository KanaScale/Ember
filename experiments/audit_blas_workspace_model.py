"""Audit one qualified Qwen3 LOAD across startup and one warm request."""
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
    config=ParallelConfig('/home/kanascale/models/Qwen3-32B',world_size=4,mode='load',
        archive=str(runs/'operator-resources-20261206/model/archive'),max_batch=64,max_context=4096,
        block_size=16,num_blocks=4097,auto_kv_capacity=True,decode_fastpath=True,
        elastic_kv=True,device_memory_budget_mib=24576,operator_resources=True)
    engine=DistributedEngine(config,log_dir=root/'workers')
    result['rank_startup']=engine.rank_startup
    result['ready']=engine._diagnostic('blas_audit',label='ready')
    assert all(r['capture_calls']==r['cuda_capture_calls']==0 for r in engine.rank_startup)
    fixture=json.loads((runs/'graph-memory-20261206/candidate/candidate/ember-load/summary.json').read_text())
    ids=fixture['input_ids'][:1];prompts=[engine.tokenizer.decode(x) for x in ids]
    assert [engine.tokenizer.encode(p) for p in prompts]==ids
    engine.tokenizer.eos_token_id=None
    result['tokens']=[r['token_ids'] for r in engine.generate_many(prompts,32)]
    assert result['tokens']==fixture['cold']['tokens'][:1]
    result['after_request']=engine._diagnostic('blas_audit',label='after_request')
    result['passed']=True
finally:
    try:
        if engine is not None:engine.close()
    finally:
        (root/'summary.json').write_text(json.dumps(result,indent=2))
