from dataclasses import replace
import torch
import pytest
from ember.distributed.config import ParallelConfig
from ember.distributed.layout import RequestSlots
from ember.execution.planning import GroupPlan
from ember.scheduling.scheduler import StepPlan,TokenTask


def test_attention_ownership_and_compatibility():
    c = ParallelConfig('model',world_size=4,attention_tp_size=2,max_batch=4,
                       ep_attention_dp=True,mode='native')
    p = GroupPlan.resolve(c,'qwen3_moe')
    layout = p.layout
    assert (layout.width,layout.attention_tp,layout.attention_dp,layout.decode_rows)==(4,2,2,2)
    slots=RequestSlots(layout,32,16,c.decode_plan)
    tasks=tuple(TokenTask(str(i),4,0,16+i,(),1,True,()) for i in range(3))
    parts=list(slots.split_decode(StepPlan(tasks,())))
    assert len(parts)==4 and parts[0]==parts[1] and parts[2]==parts[3]
    assert sorted(t.request_id for part in parts[::2] for t in part.tasks if t.sample)==['0','1','2']
    identity=dict(configuration=c.compatibility(),model=dict(model_type='qwen3_moe'))
    record=dict(execution_plan=p.archive(identity,'x'),ranks=[dict(attention_profile='x')]*4)
    assert GroupPlan.restore(c,identity,record)[0]==p
    with pytest.raises(ValueError,match='partition'):
        GroupPlan.restore(replace(c,attention_tp_size=1),identity,record)


def test_leader_gather():
    from ember.distributed.attention_groups import GroupedCollective
    groups=[GroupedCollective(None,32,torch.float32,topology=(r,4),tp=2,gather_capacity=16)
            for r in range(4)]
    rows=[]
    for r,g in enumerate(groups):
        g.gather_buffer=torch.empty(16)
        g._reduce=lambda stage:None
        rows.append(g.all_gather(torch.full((2,4),float(1+r//2))))
    table=sum(rows)
    for r,g in enumerate(groups):
        assert (table[g.attention_owner]==1+r//2).all()
        if r%2:
            assert not rows[r].any()
