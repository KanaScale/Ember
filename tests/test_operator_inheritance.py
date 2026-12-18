import json
from dataclasses import replace

import pytest

from ember.distributed import config as configs
from ember.models.adapter import register_model, model_adapter, validate_model_execution


def test_operator_inheritance(tmp_path, monkeypatch):
    monkeypatch.setattr(configs,'MODEL_REGISTRY',{})
    raw = dict(model_type='equivalent',num_attention_heads=8,num_key_value_heads=4,
               head_dim=128,hidden_size=1024,vocab_size=32,num_hidden_layers=1,intermediate_size=1024)
    (tmp_path/'config.json').write_text(json.dumps(raw))
    register_model('equivalent','ember.models.adapter:Qwen3TPAdapter',revision='1',startup_like='qwen3')
    base = configs.ParallelConfig(str(tmp_path),world_size=4,max_batch=4,max_context=128,
                                  optimized=True,attention='flashinfer',decode_fastpath=True)
    for flag, key in [('decode_fusion','qk_norm'),('decode_reduce_norm','residual'),
                      ('prefill_qkv_fusion','qk_norm')]:
        c = replace(base,operator_resources=flag=='prefill_qkv_fusion', **{flag:True})
        assert validate_model_execution(c,raw) is None
        assert model_adapter(c,raw,object()).config.qk_norm
        ops = dict(c.adapter_spec['operators'])
        del ops[key]
        with pytest.raises(ValueError,match=flag):
            validate_model_execution(replace(c,adapter_spec=dict(c.adapter_spec,operators=ops)),raw)
        with pytest.raises(ValueError,match='implementation'):
            model_adapter(replace(base,adapter_spec=dict(c.adapter_spec,operators=ops)),raw,object())
    other = replace(base,adapter_spec=dict(base.adapter_spec,revision='2'))
    assert base.compatibility()!=other.compatibility()
    from ember.distributed.engine import _model_identity
    from ember.distributed.config import validate_archive
    (tmp_path/'complete.json').write_text(json.dumps(dict(format='ember-tp-v2',identity=_model_identity(base),
                                                          ranks=[{'rank':r} for r in range(4)])))
    with pytest.raises(ValueError,match='differ|mismatch|incompatible'):
        validate_archive(tmp_path,_model_identity(other))
