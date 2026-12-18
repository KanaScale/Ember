import torch

from ember.models.mtp import MTP
from ember.scheduling.sampling import Sampler
from tests.test_hybrid_packets import small_model


def make(slots=1):
    model = small_model()
    w = {k.replace('layers.1.','layers.0.'):v for k,v in model.weights.items()
         if k.startswith('layers.1.')}
    for k in ('norm','pre_fc_norm_embedding','pre_fc_norm_hidden'):
        w[k+'.weight'] = torch.zeros(8)
    w['fc.weight'] = torch.randn(8,16)*.2
    return MTP(model,dict(num_attention_heads=2,num_key_value_heads=1,head_dim=4,rms_norm_eps=1e-6),w,32,slots)


@torch.inference_mode()
def test_mtp_state():
    m = make()
    ids = (1,7,6)
    s = Sampler(None,32,ids,[])
    m.state.history.zero_()
    m.state.matrix.zero_()
    expected = []
    for i in range(10):
        _, logits = m.target(ids if not i else expected[-1:], 0 if not i else len(ids)+i-1)
        expected.append(int(logits.argmax()))
    result = m.generate(ids,10,s)
    assert result['token_ids']==expected
    assert result['speculation']['rollbacks']>0
    # Force a fully accepted prefix, including a bonus, then stop at EOS.
    def propose(hidden,shifted,start,row=0):
        i = start+len(hidden)-len(ids)+1
        return torch.eye(32)[expected[i]]
    m.propose = propose
    result = m.generate(ids,10,s)
    assert result['token_ids']==expected
    assert result['speculation']['accepted']==4
    s.eos.add(expected[0])
    assert m.generate(ids,10,s)['token_ids']==expected[:1]


@torch.inference_mode()
def test_graph_packets_and_final_padding():
    m = make()
    ids = (1,7,6)
    s = Sampler(None,32,ids,[])
    expected = m.generate(ids,30,s)
    m.reset()
    m.replay = lambda i,x,z: m.verify_packet(torch.tensor([[x,i],[z,i+1]])).tolist()
    assert m.generate(ids,30,s)==expected
    assert m.generate(ids,2,s)['token_ids']==expected['token_ids'][:2]


@torch.inference_mode()
def test_incremental_cancel_and_reuse():
    from types import SimpleNamespace
    m = make()
    ids = (1,7,6)
    sampler = Sampler(None,32,ids,[])
    job = SimpleNamespace(rows=[ids],body=dict(limit=8,mtp=sampler,sink=None),
                          future=SimpleNamespace(cancelled=lambda:False))
    expected = m.generate(ids,8,sampler)
    m.start(1,job)
    assert not m.advance() and not m.state.free
    m.release(1)
    m.start(2,job)
    for _ in range(8):
        done = m.advance()
        if done:
            break
    assert done[2]==expected and not m.live and not m.state.live


@torch.inference_mode()
def test_pairs_mixed_positions():
    from types import SimpleNamespace
    m = make(3)
    m.reset()
    expected = {}
    for key,ids in enumerate(((4,5),(7,3,6,2),(9,))):
        s = Sampler(None,32,ids,[])
        expected[key] = m.generate(ids,9+key,s)
    m.replay = True
    widths = []
    def replay(waiting):
        rows = []
        widths.append(len(waiting))
        for slot,(pos,t,z) in waiting:
            rows.extend(((t,pos,slot),(z,pos+1,slot)))
        return m.verify_packet(torch.tensor(rows)).tolist()
    def packet_prefill(ids, slot):
        return torch.cat([m.prefill_packet(torch.tensor([[token,i,slot]]))
                          for i,token in enumerate(ids)])
    m.prefill = packet_prefill
    m.replay_batch = replay
    for key,ids in enumerate(((4,5),(7,3,6,2),(9,))):
        s = Sampler(None,32,ids,[])
        job = SimpleNamespace(rows=[ids],body=dict(limit=9+key,mtp=s,sink=None),
                              future=SimpleNamespace(cancelled=lambda:False))
        m.start(key,job)
    done = {}
    while m.live:
        done.update(m.advance())
    assert 3 in widths and not m.state.live
    assert done==expected


def test_sample_and_cancel():
    m = make()
    def run(cancel):
        s = Sampler(None,32,[9],[],temperature=.8,seed=91,top_k=6,top_p=.8)
        return m.generate((9,),7,s,cancelled=lambda:cancel)
    assert run(False)==run(False)
    assert len(run(True)['token_ids'])==1
