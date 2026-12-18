from types import SimpleNamespace

import numpy as np
import pytest

from ember.scheduling.scheduler import Request, Scheduler


@pytest.mark.parametrize('k,p', [(0,1.), (0,.9), (4,1.), (4,.7), (1,.1)])
def test_device_draw_matches_cpu(k,p):
    import torch
    from ember.execution.device_sampling import draw
    from ember.scheduling.sampling import Sampler
    opts = dict(temperature=.72, top_k=k, top_p=p, seed=42, min_tokens=12, logit_bias={1:1})
    a,b = [Sampler(None,7,[],[6],**opts) for _ in range(2)]
    req = Request('x',(1,),64)
    row = torch.tensor([2.,1.,-2.,1.,2.,0.,8.])
    for _ in range(32):
        assert draw(row,b.device_draw(req)).item()==a.choose(row.numpy(),req)
    assert row[1]==1


def test_device_rows_with_greedy_and_host():
    import torch
    from ember.execution.score_rows import pack_scores
    from ember.scheduling.sampling import Sampler, score_batch
    s = Scheduler(max_batch=4,max_context=16,block_size=2,num_blocks=16)
    for key in 'abcd':
        s.submit(Request(key,(1,),4))
    rows = torch.eye(4)*20
    samplers = {'a':Sampler(None,4,[],[],temperature=.3,seed=45),
                'c':Sampler(None,4,[],[],logprobs=2),
                'd':Sampler(None,4,[],[],temperature=.4,top_k=2,seed=2)}
    def rpc(op, **kw):
        assert [i for i,_ in kw['draws']]==[0,3]
        buf = pack_scores(rows,kw['greedy_rows'],0,4,draws=kw['draws'])
        assert len(buf)==32
        return [dict(scores=buf)]
    e = SimpleNamespace(_sampling=samplers, scheduler=s, _rpc=rpc,identity={'model':{'vocab_size':4}})
    assert score_batch(e,s.plan().tasks)==dict(a=0,b=1,c=2,d=3)
    assert samplers['c'].records[0]['token_id']==2


def test_device_draw_exclusions():
    from ember.scheduling.sampling import Sampler
    for options in (dict(logprobs=1),dict(repetition_penalty=.9),dict(sampling_backend='cpu')):
        assert not Sampler(None,5,[],[],temperature=.5,**options).can_sample_on_device()
    with pytest.raises(ValueError):
        Sampler(None,5,[],[],sampling_backend='unknown')


def test_priority_stable_and_abort_while_pending():
    s = Scheduler(max_batch=2,max_context=8,block_size=2,num_blocks=16)
    for i,p in enumerate([0,3,3,1,9]):
        s.submit(Request(str(i),(2,),1,priority=p))
    s.abort('1')
    plan = s.plan()
    assert [t.request_id for t in plan.tasks]==['4','2']
    s.complete(plan,{'4':3,'2':4})
    assert [t.request_id for t in s.plan().tasks]==['3','0']
    for p in (-1,True,1.5,256):
        with pytest.raises(ValueError):
            Request('x',(1,),3,priority=p)


def test_request_and_token_caps_are_atomic():
    from concurrent.futures import Future
    from ember.scheduling.admission import Admission
    from ember.distributed.config import ParallelConfig
    assert ParallelConfig('x',max_inflight_requests=3,max_inflight_tokens=9).compatibility()==ParallelConfig('x').compatibility()
    with pytest.raises(ValueError):
        ParallelConfig('x',max_inflight_requests=-1)
    limits = Admission(2,6)
    a,b,c = [Future() for _ in range(3)]
    r = Request('a',(1,2),2)
    limits.reserve([(r,a)])
    with pytest.raises(BlockingIOError):
        limits.reserve([(r,b),(r,c)])
    with pytest.raises(BlockingIOError):
        limits.reserve([(Request('d',(1,),4),b)])
    assert limits.stats()['requests']==1 and limits.stats()['rejected']==3
    limits.reserve([(r,b)])
    a.cancel()
    b.set_exception(TimeoutError())
    assert not (limits.tokens or limits.requests)
    limits.reserve([(r,c)])
    c.set_result(None)
    assert not limits.tokens
