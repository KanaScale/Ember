import torch
import pytest
from ember.distributed.config import ParallelConfig
from ember.execution.planning import GroupPlan
from ember.models.int8_experts import ordered_sum


def test_partition_contract():
    model=dict(model_type='qwen3_moe',ember_experts=dict(format='int8'))
    cfg=ParallelConfig('model',world_size=4,attention_tp_size=2,mode='native')
    identity=dict(model=model,configuration=cfg.compatibility())
    plan=GroupPlan.resolve(cfg,model['model_type'],model=model)
    assert plan.experts.logical_partitions==2
    record=dict(execution_plan=plan.archive(identity,'x'),ranks=[dict(attention_profile='x')]*4)
    assert GroupPlan.restore(cfg,identity,record)[0]==plan
    legacy=GroupPlan.resolve(cfg,model['model_type'])
    record['execution_plan']=legacy.archive(identity,'x')
    with pytest.raises(ValueError,match='fresh SAVE'):
        GroupPlan.restore(cfg,identity,record)
    for tp in (1,4):
        c=ParallelConfig('model',world_size=4,attention_tp_size=tp)
        assert not GroupPlan.resolve(c,model['model_type'],model=model).experts.logical_partitions


def test_split_routes_preserve_tp_rounding():
    torch.manual_seed(33)
    x=torch.randn(4,8,1024)
    ids=torch.randperm(32).view(4,8)
    def parts(n):
        return [torch.where((ids//(32//n)==i).unsqueeze(-1),x,0.) for i in range(n)]
    def original(n):
        return torch.stack([t.sum(1).bfloat16() for t in parts(n)]).sum(0)
    assert not torch.equal(original(2),original(4))
    assert torch.equal(original(2),ordered_sum(sum(parts(4)),ids,16,2,torch.bfloat16))
