"""Adjacent LOADs under one lease. Reuse the verified P49 archives."""
import json
from pathlib import Path
import sys
import time
from experiments.text_allocation import sha
from experiments.extension_quality import benchmark, evaluate


def main(out, tag, start):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    previous = out.parent/tag
    lora = 'lora' in tag
    ref = json.loads((previous/('save.json' if lora else 'load.json')).read_text())
    archive = previous/'archive'
    if ref['adapter']:
        from ember.weights.graph_lora import prepare_layout
        alias = 'a'
        path = out.parent/'left' if 'int8' in tag else out.parents[1]/'service-20261217/lora-left'
        adapters = {alias:path}
        layout = prepare_layout(ref['model'],adapters)
    else:
        alias=adapters=layout=None
    c = ParallelConfig(model=ref['model'],world_size=1,mode='load',archive=str(archive),
        max_batch=4,max_context=160,num_blocks=48,block_size=16,attention='flashinfer',
        prefill_chunk_size=32,decode_fastpath=True,optimized=True,overlap_weight_loading=True,
        operator_resources=bool(alias),activation_arena=bool(alias),lora_graph=layout)
    e = DistributedEngine(c,log_dir=out/(tag+'-worker'),lora_adapters=adapters)
    try:
        ready=time.monotonic()-start
        (out/(tag+'.ready')).touch()
        e.tokenizer.eos_token_id=None
        extra = {}
        if alias:
            assert e.submit_many(['The capital of France is'],8,adapter=alias)[0].result()['token_ids']==ref['probe']
            extra = dict(**evaluate(e,alias),base=evaluate(e,None),adapter=ref['adapter'])
            (out/(tag+'.scores.json')).write_text(json.dumps(extra,indent=2))
            print('scores',extra['score'],extra['base']['score'],flush=True)
        row=benchmark(e,alias,reset=bool(alias))
        if not alias:
            assert row.pop('ids')==ref['ids']
    finally:
        e.close()
    stats=e.execution_stats()
    assert not stats['rank_final'][0]['cuda_capture_calls'] and not stats['kv_preemptions']
    assert {str(p.relative_to(previous)):sha(p) for p in archive.rglob('*') if p.is_file()}==json.loads(
        (previous/'archive.json').read_text())
    row.update(ready=ready,preemptions=stats['kv_preemptions'],identical=True)
    print({k:v for k,v in row.items() if k!='ids'},flush=True)
    (out/(tag+'.json')).write_text(json.dumps(row,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
