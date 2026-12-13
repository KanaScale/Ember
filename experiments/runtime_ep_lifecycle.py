"""SAVE/LOAD the tiny EP fixture and compare generated token IDs."""
import json
import os
from pathlib import Path
import time

from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine


class Tokenizer:
    eos_token_id = None

    def decode(self, ids, **kwargs):
        return ' '.join(map(str, ids))


root = Path('/home/kanascale/Ember/experiments/runs/ep-fixture-20261210')
model = root / 'model'
pure_ep = os.environ.get('EMBER_PURE_EP') == '1'
archive = root / ('archive-pure-ep4' if pure_ep else 'archive')
results = []
for mode in ('save', 'load'):
    config = ParallelConfig(model=str(model), world_size=4,
                      attention_tp_size=1 if pure_ep else 0, mode=mode, archive=str(archive),
                      max_batch=2, max_context=64, block_size=16, num_blocks=32,
                      prefill_chunk_size=16, attention='flashinfer', dtype='bfloat16',
                      optimized=True, decode_fastpath=not pure_ep, worker_cpu_affinity=False)
    started = time.monotonic()
    engine = DistributedEngine(config, tokenizer=Tokenizer(), log_dir=root / f'{mode}-logs')
    try:
        startup = time.monotonic() - started
        tokens = engine.submit_token_ids([[1, 2, 3], [4, 5, 6]], max_new_tokens=4)
        answers = [future.result(timeout=60) for future in tokens]
        results.append(dict(mode=mode, startup_seconds=startup,
                            generated=[answer['token_ids'] for answer in answers],
                            rank_capture=[rank['cuda_capture_calls'] for rank in engine.rank_startup]))
    finally:
        engine.close()
    (root / ('result-pure-ep4.json' if pure_ep else 'result.json')).write_text(
        json.dumps(results, indent=2), encoding='utf-8')
assert results[0]['generated'] == results[1]['generated']
print(json.dumps(results), flush=True)
