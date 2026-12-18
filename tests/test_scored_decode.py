from types import SimpleNamespace

import pytest
import torch

from ember.execution.score_buffer import ScoreBuffer
from ember.execution.score_rows import pack_scores
from ember.scheduling.sampling import Sampler, score_batch
from ember.scheduling.scheduler import Request, Scheduler


def test_local_score_writer():
    from ember.models.tp_fastpath import VocabHead
    head = VocabHead(4,8,bias=False)
    head.vocab_size = 7
    head.collective = SimpleNamespace(rank=0,all_gather=lambda v:v.unsqueeze(0))
    model = SimpleNamespace(lm_head=head,greedy_output=True)
    buffer = ScoreBuffer(model,8)
    x = torch.randn(3,4)
    with torch.inference_mode():
        expected = head.greedy(x)
        with buffer.capture(head):
            assert torch.equal(expected,head.greedy(x))
            assert torch.equal(torch.nn.functional.linear(x,head.weight),buffer.local[:3])
    assert 'greedy' not in vars(head)


@pytest.mark.parametrize('temperature,count',[(0.,0),(0.,3),(.7,2),(.8,7)])
def test_mixed_device_records(temperature,count):
    s = Scheduler(max_batch=4,max_context=16,block_size=2,num_blocks=16)
    for key in 'abcd':
        s.submit(Request(key,(1,),4))
    rows = torch.tensor([[2.,3.,1.,1.,9.],[1.,1.,0.,2.,0.],[0.,1.,0.,0.,2.],[1.,2.,3.,4.,3.]])
    options = dict(temperature=temperature,logprobs=count,top_k=4,top_p=.9,min_tokens=1,seed=23)
    sampler = Sampler(None,5,[],[4],**options)
    ref = Sampler(None,5,[],[4],**options)
    expected = ref.choose(rows[0].numpy(),s.get('a'))
    samplers = {'a':sampler,'b':Sampler(None,5,[],[],temperature=.8,top_k=1),
                'c':Sampler(None,5,[],[],logprobs=1,sampling_backend='cpu')}
    def rpc(op,**kw):
        assert kw['replay_scores']
        buf = pack_scores(rows,kw['greedy_rows'],0,5,draws=kw['draws'])
        assert len(buf)==4*(2+count*2+1+5+2)
        return [dict(scores=buf)]
    e = SimpleNamespace(_score_graph=True,_sampling=samplers,scheduler=s,_rpc=rpc,identity={'model':{'vocab_size':5}})
    plan = s.plan()
    assert score_batch(e,plan.tasks,plan=plan)==dict(a=expected,b=3,c=4,d=3)
    assert sampler.records[0]['logprob']==pytest.approx(ref.records[0]['logprob'],abs=1e-6)
    assert [t['token_id'] for t in sampler.records[0]['top_logprobs']]==[
        t['token_id'] for t in ref.records[0]['top_logprobs']]


@pytest.mark.parametrize('sparse',[True,False])
@pytest.mark.parametrize('temp',[0.,.7])
def test_constrained_draw_matches_host(sparse,temp):
    from ember.execution.device_sampling import draw
    from ember.scheduling.constraints import Constraint
    import numpy as np
    limit = 4099
    grammar = Constraint.__new__(Constraint)
    grammar.vocab = limit
    grammar.mask = np.zeros((1,(limit+31)//32),np.int32)
    allowed = [7,31,4098] if sparse else list(range(7,limit,3))
    for i in allowed:
        grammar.mask.view(np.uint32)[0,i//32] |= np.uint32(1<<(i%32))
    grammar.matcher = SimpleNamespace(fill_next_token_bitmask=lambda _:True)
    grammar.advance = lambda _:False
    sampler = Sampler(None,limit,[],[],temperature=temp,seed=3,logprobs=4)
    ref = Sampler(None,limit,[],[],temperature=temp,seed=3,logprobs=4)
    sampler.constraint = ref.constraint = grammar
    req = Request('x',(1,),8)
    row = torch.arange(limit,dtype=torch.float32)%23
    assert sampler.can_sample_on_device(scores=True) and grammar.packed()[0]==sparse
    options = sampler.device_draw(req)
    target = ref.choose(row.numpy(),req)
    grammar.mask.fill(0)
    values = draw(row,options)
    assert values[0].item()==target
    assert values[1].item()==pytest.approx(ref.records[0]['logprob'],abs=1e-6)
    assert [int(i) for i,p in values[2:].reshape(-1,2) if torch.isfinite(p)]==[
        r['token_id'] for r in ref.records[0]['top_logprobs']]
    assert draw(row,sampler.device_draw(req))[0]==-1


def test_batched_device_lookup_oracle():
    from ember.execution.draft_lookup import lookup_batch
    from ember.scheduling.speculation import lookup
    import random
    rng = random.Random(13)
    histories = [(0,), (1,2,1,2), (1,2,1,2,1), (7,)*32, (1,2,3,4,5)]
    histories += [tuple(rng.randrange(5) for _ in range(i)) for i in range(1,101)]
    widths = [rng.randrange(8) for _ in histories]
    for window in (1,3,8):
        expected = [lookup(h,w,window) for h,w in zip(histories,widths,strict=True)]
        assert lookup_batch(histories,widths,'cpu',window)==expected


def test_speculative_batch_stops_each_row_at_its_own_boundary():
    from ember.scheduling.speculation import Speculation, run_batch
    sched = Scheduler(max_batch=8,max_context=24,block_size=4,num_blocks=16)
    engine = SimpleNamespace(scheduler=sched,config=SimpleNamespace(max_batch=8,
                             prefill_chunk_size=8,attention='flashinfer',decode_fastpath=True))
    reqs = [Request('a',(1,),8),Request('b',(2,),5)]
    for req in reqs:
        req.sampler = Sampler(None,16,req.prompt_tokens,[9])
        sched.submit(req)
    sched.complete(sched.plan(),dict(a=1,b=2))
    specs = [Speculation(engine,r,4,None) for r in reqs]
    published = []
    def rpc(op,**kw):
        if op=='draft_lookup':
            assert kw['widths']==[2,2]
            return [dict(drafts=[(3,4),(9,8)])]
        assert op=='sample_batch' and kw['verify']
        assert [len(c.token_ids) for c in kw['chunks']]==[3,3]
        return [dict(verified=[3,7,6,9,8,2])]
    engine._rpc = rpc
    engine._publish = lambda updates,done:published.append((list(updates),[r.request_id for r in done]))
    assert run_batch(engine,sched.plan(),reqs,specs)
    assert reqs[0].generated==[1,3,7] and reqs[0].processed==3
    assert reqs[1].generated==[2,9] and reqs[1].processed==2
    assert published==[(['a','b'],['b']),(['a'],[])]
    assert [spec.stats['accepted'] for spec in specs]==[1,1]
    assert sched.plan().tasks[0].position==3
