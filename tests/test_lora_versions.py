from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch
import torch
import pytest
from ember.weights.adapter_versions import Versions
from ember.weights.batched_lora import AdapterBank
from ember.weights.quantize import prepare
from ember.models.weight_only import unpack
from tests.test_weight_only import model_dir
from tests.test_lora import bundle, local, logits, ALL


def test_pin_swap_retire():
    bank = Versions([SimpleNamespace(_adapters={'a':{}})]*2)
    old = Future()
    assert bank.submit('a',lambda k:old if k=='a' else None) is old
    with patch('ember.weights.adapter_versions.change',return_value=[dict(digest='new',slot=2)]*2) as change:
        with pytest.raises(ValueError):
            bank.publish('a',None)
        bank.publish('a','v2',replace=True)
        assert bank.report()['active']['a'] != 'a'
        bank.collect()
        assert change.call_count==1
        old.set_result(3)
        bank.collect()
        assert change.call_args.args[1:]==('a',None)
        with pytest.raises(ValueError):
            bank.submit('a',lambda k:(_ for _ in ()).throw(ValueError()))
        assert not bank.report()['pins']
        with patch('ember.weights.adapter_versions.change',side_effect=ValueError('bad')):
            active = bank.report()['active']
            with pytest.raises(ValueError):
                bank.publish('a','bad',replace=True)
            assert bank.report()['active']==active


def test_int8_lora_reference(tmp_path):
    root = model_dir(tmp_path/'base')
    q = tmp_path/'int8'
    prepare(root,q,'int8',group=16)
    plan,delta = bundle(q,'factors',ALL)
    model = local(q,0,1)
    cfg = SimpleNamespace(world_size=1,attention_tp_size=0,optimized=True)
    bank = AdapterBank(model,cfg,0,{'q':plan})
    before = logits(model)
    with bank.route(model,['q'],[SimpleNamespace(token_ids=(1,3,5))],True):
        result = logits(model)
    torch.testing.assert_close(logits(model),before,rtol=0,atol=0)
    from ember.models.qwen3 import Qwen3Config,Qwen3ForCausalLM
    from safetensors.torch import load_file
    data = load_file(next(q.glob('*.safetensors')))
    ref = Qwen3ForCausalLM(Qwen3Config.from_directory(root))
    for name,p in ref.named_parameters():
        weight = data[name].float()
        if weight.ndim==2 and name.endswith('_proj.weight'):
            weight = unpack(data[name],data[name.replace('.weight','.scales')],None,'int8',16,torch.float32)
            weight = weight+delta.get(name,0)
        p.data.copy_(weight)
    torch.testing.assert_close(logits(ref),result,rtol=1e-4,atol=1e-5)
    assert not torch.equal(result,before)
