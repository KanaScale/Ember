from types import SimpleNamespace
import numpy as np

from ember.scheduling.rejection import correct, distribution, draw
from ember.scheduling.sampling import Sampler
from ember.scheduling.scheduler import Scheduler, Request
from ember.scheduling.speculation import Speculation, run_batch


def test_correction():
    p = np.array([.1,.3,.6])
    q = np.array([.7,.2,.1])
    target = np.log([p,p])
    s = Sampler(None,3,[],[],temperature=1,seed=17)
    for model in (True,False):
        counts = np.zeros(3)
        for _ in range(10000):
            draft = draw(q,s.rng) if model else 0
            output = correct([draft],target,[q] if model else [],s)
            counts[output[0]] += 1
        print('model' if model else 'lookup',counts)
        np.testing.assert_allclose(counts/10000,p,atol=.015)
    s.k,s.p = 2,.6
    np.testing.assert_equal(distribution(target[0],s),[0,0,1])


def test_mixed_shards_and_rollback():
    sched = Scheduler(max_batch=8,max_context=24,block_size=4,num_blocks=16)
    e = SimpleNamespace(scheduler=sched,config=SimpleNamespace(max_batch=8,
                        prefill_chunk_size=8,attention='flashinfer',decode_fastpath=True))
    reqs = [Request('a',(1,),6),Request('b',(2,),5)]
    for i,r in enumerate(reqs):
        r.sampler = Sampler(None,4,r.prompt_tokens,[],temperature=1-i,seed=137,top_k=1)
        sched.submit(r)
    sched.complete(sched.plan(),dict(a=1,b=2))
    specs = [Speculation(e,r,1,None) for r in reqs]
    rows = np.eye(4,dtype=np.float32)[[1,3,0,2]]
    def rpc(op,**kw):
        if op=='draft_lookup':
            return [dict(drafts=[(1,),(2,)])]
        assert kw['verify_logits'] and not kw['verify']
        return [dict(scores=x.tobytes()) for x in np.split(rows,2,axis=1)]
    e._rpc = rpc
    e._publish = lambda *args:None
    plan = sched.plan()
    state = reqs[0].sampler.rng.bit_generator.state
    rows[3,0] = np.nan
    assert not run_batch(e,plan,reqs,specs)
    assert reqs[0].sampler.rng.bit_generator.state == state
    assert [r.processed for r in reqs]==[1,1]
    assert [r.generated for r in reqs]==[[1],[2]]
    rows[3,0] = 0
    assert run_batch(e,plan,reqs,specs)
    assert [r.generated for r in reqs]==[[1,1,3],[2,0]]
    assert [r.processed for r in reqs]==[3,2]
