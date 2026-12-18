from types import SimpleNamespace
import torch
from ember.distributed.draft_group import DraftGroup,RankDraft
from ember.execution.text_protocol import TextConfig
from tests.test_mtp import make


@torch.inference_mode()
def test_group_cancel_and_reuse():
    TextConfig('x','hybrid',tp_size=2,mtp=True)
    m=make(2)
    m.reset()
    rank=RankDraft(m)
    def call(op,value):
        return rank.advance(value) if op=='advance' else rank.release(value)
    group=DraftGroup(SimpleNamespace(call=call),2)
    ids=(1,2,3)
    sampler=SimpleNamespace(temp=0,eos=set())
    expected=m.generate(ids,8,sampler)
    def start(key):
        group.start(key,SimpleNamespace(rows=[ids],body=dict(limit=8,mtp=sampler,sink=None),results=[]))
    start('a')
    start('b')
    assert not group.free and not group.advance()
    group.release('b')
    start('c')
    done={}
    for _ in range(9):
        done.update(group.advance())
        if not group.live:
            break
    assert done=={'a':expected,'c':expected}
    assert not m.live and not m.state.live
