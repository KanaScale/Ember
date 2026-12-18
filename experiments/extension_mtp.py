"""Compare restored hybrid greedy service and opt-in one-step MTP, same archive."""
import json
import os
from pathlib import Path
import sys
import time

from ember.distributed.text_worker import TextWorker
from ember.execution.text_protocol import TextConfig


def main(out, phase, started):
    archive = out.parents[1]/'text-tasks-20261217/batch2/hybrid/archive'
    if phase!='control':
        archive = out/'archive'
    mode = 'save' if phase=='save' else 'load'
    c = TextConfig(os.environ['M']+'/Qwen3.5-0.8B','hybrid',128,4,mode,str(archive),
                   block_size=4,num_blocks=129,chunk_size=16,mtp=phase!='control')
    e = TextWorker(c)
    try:
        ready = time.monotonic()-started
        (out/(phase+'.ready')).touch()
        import torch
        torch.cuda.reset_peak_memory_stats()
        prompt = 'Count the numbers from one to one hundred: 1, 2, 3, 4,'
        options = dict(speculative_tokens=1) if c.mtp else {}
        def run():
            return e.submit_generation(prompt,32,**options).result()
        warm = run()
        print(ready,warm,flush=True)
        assert len(warm['token_ids'])==32
        torch.cuda.synchronize()
        t = time.monotonic()
        rows = [run() for _ in range(4)]
        torch.cuda.synchronize()
        elapsed = time.monotonic()-t
        assert all(row==warm for row in rows)
        stats = e.execution_stats()
        assert (mode=='save') == bool(stats['captures'])
        rec = dict(config=vars(c),ready=ready,output=warm,tps=128/elapsed,seconds=elapsed,
                   allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   preemptions=stats['preemptions'],replays=stats['replays'])
        rec['buckets'] = stats['buckets']
        rec['captures'] = stats['captures']
        if c.mtp:
            assert stats['replays']>0
            ref = json.loads((out/'control.json').read_text())
            rec['identical'] = ref['output']['token_ids']==warm['token_ids']
            def sampled():
                return e.submit_generation(prompt,16,speculative_tokens=1,
                       temperature=.8,seed=41,top_k=16,top_p=.9).result()
            rec['sampled'] = sampled()
            assert rec['sampled']==sampled()
            assert e.submit_generation(prompt,32).result()['token_ids']==ref['output']['token_ids']
        (out/(phase+'.json')).write_text(json.dumps(rec,indent=2))
        print(rec['tps'],rec.get('identical'),rec.get('sampled'),flush=True)
        if c.mtp:
            assert rec['identical']
    finally:
        e.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
