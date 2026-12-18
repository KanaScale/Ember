"""TP4 correction on real sharded logits and a rejected verification reply."""
from pathlib import Path
import sys

from experiments.startup_fairness import clock, read, write


def main(folder):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    cfg = ParallelConfig(**read(folder/'config.json'))
    assert cfg.score_graph
    engine = DistributedEngine(cfg)
    try:
        write(folder/'marks.json',dict(ready=clock()))
        engine.tokenizer.eos_token_id = None
        prompt = 'Repeat exactly: '+('red blue green '*10)+'red'
        def run(**opts):
            engine.trim_kv_cache()
            return engine.submit_generation(prompt,24,**opts).result(60)
        ref = run()
        greedy = run(speculative_tokens=3)
        assert greedy['token_ids']==ref['token_ids']
        opts = dict(speculative_tokens=3,temperature=.8,seed=17,top_k=8,top_p=.9)
        sampled = run(**opts)
        assert sampled['speculation']['accepted']>0
        assert run(**opts)['token_ids']==sampled['token_ids']
        # Deterministic top-1 lets us compare fallback with ordinary greedy.
        rpc = engine._rpc
        faults = []
        def inject(op,**kw):
            rows = rpc(op,**kw)
            if not faults and kw.get('verify_logits'):
                faults.append([len(r['scores']) for r in rows])
                rows[0]['scores'] = rows[0]['scores'][:-1]
            return rows
        engine._rpc = inject
        try:
            recovered = run(**dict(opts,top_k=1))
        finally:
            del engine._rpc
        assert faults and recovered['speculation']['rollbacks']==1
        assert recovered['token_ids']==ref['token_ids']
        assert not engine.scheduler.has_work
        write(folder/'service.json',dict(verified=True,greedy=greedy,sampled=sampled,
                                         recovered=recovered,reply_bytes=faults[0]))
    finally:
        engine.close()
        write(folder/'engine.json',engine.execution_stats())


if __name__=='__main__':
    main(Path(sys.argv[1]))
