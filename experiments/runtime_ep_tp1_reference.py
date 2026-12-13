"""Compare EP4 checkpoint execution with the same MoE model on one GPU."""
import json
from pathlib import Path

from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine


class Tokenizer:
    eos_token_id = None

    def decode(self, ids, **kwargs):
        return ' '.join(map(str, ids))


root = Path('/home/kanascale/Ember/experiments/runs/ep-fixture-20261210')
config = ParallelConfig(model=str(root / 'model'), world_size=1, mode='native',
                  max_batch=2, max_context=64, block_size=16, num_blocks=32,
                  prefill_chunk_size=16, attention='flashinfer', dtype='bfloat16',
                  optimized=True, decode_fastpath=True, worker_cpu_affinity=False)
engine = DistributedEngine(config, tokenizer=Tokenizer(), log_dir=root / 'tp1-logs')
try:
    answers = [future.result(timeout=60) for future in engine.submit_token_ids(
        [[1, 2, 3], [4, 5, 6]], max_new_tokens=4)]
    actual = [answer['token_ids'] for answer in answers]
finally:
    engine.close()
expected = json.loads((root / 'result.json').read_text())[1]['generated']
print(dict(tp1=actual, ep4=expected), flush=True)
assert actual == expected
