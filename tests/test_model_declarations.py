"""Registration follows the implementation and keeps worker imports lazy."""
from dataclasses import asdict,replace
import json
from unittest.mock import patch
import pytest
from ember.distributed import config
from ember.distributed.layout import GroupLayout
from ember.distributed.topology import ParallelTopology
from ember.execution.planning import GroupPlan
from ember.execution.text_protocol import TextConfig
from ember.models.adapter import register_model,task_capability,model_adapter,validate_model_execution


@pytest.mark.parametrize('tp',[1,2,4])
def test_ep_alias_and_child(tmp_path,monkeypatch,tp):
    monkeypatch.setattr(config,'MODEL_REGISTRY',{})
    raw=dict(model_type='audit',vocab_size=32,hidden_size=2048,intermediate_size=768,
        num_hidden_layers=1,num_attention_heads=16,num_key_value_heads=2,head_dim=128,
        num_experts=128,num_experts_per_tok=8,moe_intermediate_size=768,norm_topk_prob=True,
        ember_experts=dict(version=1,format='int8',scale='bf16-output-row',zero=128))
    (tmp_path/'config.json').write_text(json.dumps(raw))
    base=config.ParallelConfig(str(tmp_path),world_size=4,attention_tp_size=tp)
    entry='ember.models.adapter:Qwen3MoeEPAdapter'
    register_model('audit',entry,revision='1')
    alias=replace(base)
    orig=GroupPlan.resolve(base,'qwen3_moe',model=dict(raw,model_type='qwen3_moe'))
    assert task_capability('audit')['family']=='expert'
    assert ParallelTopology.from_config(alias,2,'audit').total_gpus==8
    assert GroupLayout.resolve(alias,'audit').expert_parallel==4
    assert GroupPlan.resolve(alias,'audit',model=raw)==orig
    assert alias.compatibility()!=base.compatibility()
    identity=dict(model=raw,configuration=alias.compatibility())
    saved=dict(execution_plan=orig.archive(identity,'fixture'),ranks=[dict(attention_profile='fixture')]*4)
    monkeypatch.setattr(config,'MODEL_REGISTRY',{})
    child=config.ParallelConfig(**asdict(alias))
    restored=GroupPlan.restore(child,identity,saved)[0]
    assert restored==orig and model_adapter(child,raw,restored).config.num_experts==128
    assert restored.experts.logical_partitions==(2 if tp==2 else 0)
    if tp==4:
        stale=replace(orig,layout=replace(orig.layout,expert_parallel=1,ffn='tensor'))
        saved['execution_plan']=stale.archive(identity,'fixture')
        with pytest.raises(ValueError,match='expert layout'):
            GroupPlan.restore(child,identity,saved)


def test_expert_declaration_is_not_a_startup_hint(tmp_path,monkeypatch):
    monkeypatch.setattr(config,'MODEL_REGISTRY',{})
    register_model('cold','test_ext:Cold',revision='2',startup_like='qwen3_moe')
    assert task_capability('cold')['family']=='decoder'
    register_model('routed','test_ext:Expert',revision='2',operators={'ffn':'expert'})
    assert task_capability('routed')['family']=='expert'
    with pytest.raises(ValueError,match='expert declaration'):
        register_model('bad','ember.models.adapter:Qwen3TPAdapter',revision='2',operators={'ffn':'expert'})
    from ember.cli import main
    register_model('audit','ember.models.adapter:Qwen3MoeEPAdapter',revision='1')
    (tmp_path/'config.json').write_text(json.dumps(dict(model_type='audit')))
    with patch('ember.distributed.engine.DistributedEngine') as factory:
        factory.return_value.generate.return_value={}
        main(['--model',str(tmp_path),'--tp-size','2','--ep-size','4','--prompt','hi'])
        assert factory.call_args.args[0].adapter_spec['model_type']=='audit'


def test_task_reasons():
    for name,task,kind in [('qwen3','generate','decoder'),('qwen3_moe','generate','expert'),
                           ('qwen3','embed','pooled'),('qwen3','rerank','pooled'),
                           ('qwen3_5_text','hybrid','hybrid')]:
        info=task_capability(name,task)
        assert info['family']==kind and info['supported'] and not info['reason']
        if task!='generate':
            assert TextConfig('stub',task).capabilities()['entry']==info['entry']
    assert not task_capability('bert','embed')['supported']
    for task in ('embed','rerank'):
        reason=task_capability('qwen3',task,tp=2)['reason']
        with pytest.raises(ValueError) as exc:
            TextConfig('stub',task,tp_size=2)
        assert str(exc.value)==reason
