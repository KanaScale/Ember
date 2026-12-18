"""Non-greedy LOAD verification on the same v3 MTP archive."""
from pathlib import Path
import os
import sys
import json
import time


def main(out, phase, started):
    from ember.execution.text_protocol import TextConfig
    from ember.distributed.text_worker import TextWorker
    c = TextConfig(os.environ['M']+'/Qwen3.5-0.8B','hybrid',128,4,'load',
        str(out.parent/'p48b/archive'),block_size=4,num_blocks=129,chunk_size=16,mtp=True)
    e = TextWorker(c)
    try:
        (out/(phase+'.ready')).touch()
        def run():
            return e.submit_generation('Count the numbers from one to one hundred: 1, 2, 3, 4,',16,
                speculative_tokens=1,temperature=.8,seed=41,top_k=16,top_p=.9).result()
        value=run()
        stats=e.execution_stats()['mtp']
        ref=json.loads((out.parent/'p48b/load.json').read_text())['sampled']
        oracle=json.loads((out.parent/'mtp2/load.json').read_text())['sampled']
        assert value==run() and value==oracle and value['speculation']==ref['stats']
        assert stats['host_score_bytes']==0
        result=dict(output=value,before=ref,after=stats)
        print(result,flush=True)
        (out/'load.json').write_text(json.dumps(result,indent=2))
    finally:
        e.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
