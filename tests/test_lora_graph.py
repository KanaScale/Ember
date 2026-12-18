import json
from types import SimpleNamespace

import pytest
import torch

from ember.distributed.config import ParallelConfig
from ember.resources.step_resources import StepResources
from ember.scheduling.scheduler import StepPlan, TokenTask
from ember.weights.graph_lora import AdapterStep, GraphFactors, graph_layout, validate_layout
from tests.test_lora import base, bundle, local, ALL
from tests.test_resource_schema import scope


def test_empty_and_changed_layout(base):
    a,_ = bundle(base,'a',ALL)
    b,_ = bundle(base,'b',['self_attn.q'])
    layout = graph_layout({'one':a,'two':b})
    assert layout==graph_layout({'z':b,'y':a})
    validate_layout(layout,{'only':b})
    for bad in ({'a':a,'b':b,'c':b}, {'a':dict(a,rank=8)}):
        with pytest.raises(ValueError):
            validate_layout(layout,bad)
    with pytest.raises(ValueError):
        validate_layout(graph_layout({'b':b}),{'a':a})
    assert 'lora_graph' not in ParallelConfig(str(base)).compatibility()
    with pytest.raises(ValueError):
        ParallelConfig(str(base),lora_graph=layout)


def test_manifest_selects_layout(base,tmp_path):
    p,_ = bundle(base,'one',ALL)
    layout = graph_layout({'one':p})
    args = dict(model=str(base),archive=str(tmp_path),mode='load',
                decode_fastpath=True,attention='flashinfer',operator_resources=True)
    (tmp_path/'complete.json').write_text(json.dumps(dict(identity=dict(configuration=dict(lora_graph=layout)))))
    assert ParallelConfig(**args).compatibility()['lora_graph']==layout


@pytest.mark.parametrize('world',[1,2,4])
def test_storage_rebinding_and_padded_packets(base,world):
    from ember.weights.batched_lora import AdapterBank
    left,_ = bundle(base,'left',ALL)
    right,_ = bundle(base,'right',['self_attn.q'])
    plans = {'left':left,'right':right}
    cfg = SimpleNamespace(world_size=world,attention_tp_size=0,optimized=True,lora_graph=graph_layout(plans))
    step = StepResources(4,8,12,4,scope(),device='cpu',adapter_slots=True)
    model = local(base,world-1,world)
    graph = GraphFactors(model,cfg,world-1,step)
    pointers = graph.report()
    refs = AdapterBank(model,cfg,world-1,plans)
    live = AdapterBank(model,cfg,world-1,plans,graph)
    for key in plans:
        for a,b in zip(refs.targets[key],live.targets[key],strict=True):
            assert a[:2]==b[:2]
            for x,y in zip(a[2:],b[2:]):
                torch.testing.assert_close(x,y)
    tasks = tuple(TokenTask(str(i),i,1,1,(1,),1,True) for i in range(3))
    step.fill_decode(4,AdapterStep(tasks,(),(2,0,1)),dense_context=False)
    assert graph.ids.tolist()==[2,0,1,0]
    step.fill_decode(1,StepPlan((tasks[0],)),dense_context=False)
    assert graph.ids.tolist()==[0,0,0,0]
    graph.reset()
    AdapterBank(model,cfg,world-1,{'new':right},graph)
    assert graph.report()==pointers
    for name,(a,b) in graph.factors.items():
        assert not a[1].count_nonzero() and not b[1].count_nonzero()
        if '.q_proj.' not in name:
            assert not a.count_nonzero() and not b.count_nonzero()
    step.close()


def test_adapter_step_preserves_copies():
    from ember.scheduling.sampling import score_batch
    from ember.scheduling.scheduler import Request
    got = []
    a,b = Request('a',(1,),4,adapter='one'),Request('b',(1,),4)
    engine = SimpleNamespace(config=SimpleNamespace(lora_graph={'version':3},decode_plan=SimpleNamespace(lookup={2:2})),_sampling={'a':None},_adapters={'one':{}},_adapter_slots={'one':1},
        scheduler=SimpleNamespace(get={'a':a,'b':b}.get),_execute_step=got.append)
    tasks = tuple(SimpleNamespace(request_id=r.request_id,sample=True) for r in (a,b))
    assert score_batch(engine,tasks,plan=StepPlan(tasks,(7,))) is None
    assert got==[AdapterStep(tasks,(7,),(1,0))]


@pytest.mark.parametrize('world',[1,2,4])
def test_packed_slot_lifecycle(base,world):
    from ember.weights.batched_lora import AdapterBank
    a,_ = bundle(base,'first',ALL)
    b,_ = bundle(base,'second',['self_attn.q'])
    layout = graph_layout({'a':dict(a,rank=16),'b':b})
    cfg = SimpleNamespace(world_size=world,attention_tp_size=0,optimized=True,lora_graph=layout)
    step = StepResources(4,8,12,4,scope(),device='cpu',adapter_slots=True)
    model = local(base,world-1,world)
    graph = GraphFactors(model,cfg,world-1,step)
    assert graph.low.shape==(4,32) and graph.storage.ndim==1
    pointers = graph.report()
    bank = AdapterBank(model,cfg,world-1,{'a':a},graph)
    def change(op,key,plan):
        return bank.change(model,cfg,world-1,graph,dict(op=op,alias=key,slot=2,plan=plan))
    def slot(i):
        return torch.cat([t[i].flatten() for pair in graph.factors.values() for t in pair])
    initial = slot(0)
    ref = AdapterBank(model,cfg,world-1,{'a':a,'b':b})
    assert 'binding_error' in change('bind_adapter','bad',dict(b,factors='stale'))
    assert change('bind_adapter','b',b)['digest']==b['digest']
    for key in ref.targets:
        for x,y in zip(bank.targets[key],ref.targets[key],strict=True):
            for u,v in zip(x[2:],y[2:],strict=True):
                torch.testing.assert_close(u,v)
    assert bank.report()==ref.report()
    change('unbind_adapter','b',None)
    assert not slot(1).count_nonzero()
    assert torch.equal(initial,slot(0))
    change('bind_adapter','new',a)
    assert torch.equal(initial,slot(1)) and graph.report()==pointers
    step.close()


def test_grouped_graph_dispatch():
    from ember.weights.graph_lora import graph_batch
    layout = {'version':5,'max_group_rows':16}
    assert graph_batch(layout,(1,),1)
    assert graph_batch(layout,(1,1,0,2,2),8)
    assert not graph_batch(layout,(1,0,2,2),4)
    assert not graph_batch(layout,(1,1,0,2),4)
    assert not graph_batch(layout,(1,)*16+(2,)*2,24)


def test_retire_one_prefix_namespace():
    from ember.cache.prefix_cache import PrefixCache
    from unittest.mock import Mock
    cache = PrefixCache(Mock(),2)
    keys = [(('a',7),8,9,10,11),(('a',7),8,9,10,12),(('b',7),8,9,10),(7,8)]
    for i,key in enumerate(keys):
        cache.publish(key,[i*3+j for j in range(3)])
    cache.discard_adapter('a')
    assert cache.match((*keys[0],13))[0]==0
    assert cache.match((*keys[2],13))[0]==4
    assert cache.match((*keys[3],13))[0]==2
    assert cache.allocator.drop.call_count==4


def test_replica_rollback_and_busy_alias(base):
    from unittest.mock import Mock
    from ember.weights.adapter_control import change, finish, stage
    from ember.distributed.engine import DistributedEngine
    plan,_ = bundle(base,'live',ALL)
    engines = []
    for i in range(2):
        e = DistributedEngine.__new__(DistributedEngine)
        e.config = SimpleNamespace(lora_graph=graph_layout({'a':plan}),model=base)
        e._adapters,e._adapter_slots,e._futures = {},{},{}
        e._rpc = Mock(return_value=[dict(digest=plan['digest'])])
        e.scheduler = Mock()
        e._diagnostic = lambda op,e=e,**kw: (stage if op=='stage_adapter' else finish)(e,**kw)
        engines.append(e)
    one,two = engines
    two._rpc.return_value = [dict(binding_error='invalid checksum')]
    with pytest.raises(ValueError,match='checksum'):
        change(engines,'a',plan['path'])
    assert all(not e._adapters and not e._staged_adapter for e in engines)
    assert all(e._rpc.call_args.args==('unbind_adapter',) for e in engines)
    two._rpc.return_value = [dict(digest=plan['digest'])]
    assert all(r['slot']==1 for r in change(engines,'a',plan['path']))
    two._futures['req'] = None
    two.scheduler.get.return_value.adapter = 'a'
    with pytest.raises(ValueError,match='in use'):
        change(engines,'a',None)
    assert all(e._adapter_slots=={'a':1} for e in engines)
    two._futures.clear()
    assert stage(one,'a',None) is None
    with pytest.raises(ValueError,match='being updated'):
        one._check_adapter('a')
    finish(one,False)
    change(engines,'a',None)
    assert all(not e._adapters for e in engines)
