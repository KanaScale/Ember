from types import SimpleNamespace
import pytest
import torch

from ember.cache.kv_cache import CacheGeometry
from ember.cache.layer_attention import WindowedKVStore, resolve_windows
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import _model_identity
from ember.execution.prefill_attention import TorchBatchPrefill
from ember.models.qwen3 import Attention, Qwen3Config


def test_automatic_and_explicit_layout(tmp_path):
    import json
    model = dict(model_type='qwen3',num_hidden_layers=3,sliding_window=32,use_sliding_window=True,
                 max_window_layers=1)
    (tmp_path/'config.json').write_text(json.dumps(model))
    assert _model_identity(ParallelConfig(str(tmp_path)))['model']['ember_windows_v1']==[0,32,32]
    model['layer_types'] = ['sliding_attention','full_attention','sliding_attention']
    assert resolve_windows(model)==(32,0,32)
    for bad in ((2,3),(1,-1,2),(False,),()):
        with pytest.raises(ValueError):
            resolve_windows(model,bad)
    with pytest.raises(ValueError):
        resolve_windows(dict(model,sliding_window=None))
    assert resolve_windows(model,(0,))==()
    cfg = ParallelConfig(str(tmp_path),attention_windows=(7,))
    record = _model_identity(cfg)
    assert record['model']['ember_windows_v1']==[7]*3
    (tmp_path/'complete.json').write_text(json.dumps(dict(identity=record)))
    loaded = ParallelConfig(str(tmp_path),mode='load',archive=str(tmp_path))
    assert loaded.attention_windows==(7,)
    assert 'attention_windows' not in ParallelConfig('normal').compatibility()


@torch.inference_mode()
def test_full_window_chunk_decode_and_batch():
    torch.manual_seed(21)
    cfg = Qwen3Config(32,16,32,2,4,2,4,1e-6,10000.,False,False)
    attn = Attention(cfg)
    cache = WindowedKVStore(CacheGeometry(2,6,2,2,4),device='cpu',dtype=torch.float32,windows=(0,3))
    x = torch.randn(7,16)
    pos,slots = torch.arange(7),torch.tensor([8,9,2,3,6,7,4])
    for layer,span in enumerate(cache.windows):
        ref = torch.cat([attn.prefill(x[max(0,i+1-span) if span else 0:i+1],layer,
                         pos[max(0,i+1-span) if span else 0:i+1],slots[max(0,i+1-span) if span else 0:i+1],
                         cache)[-1:] for i in range(7)])
        torch.testing.assert_close(attn.prefill(x,layer,pos,slots,cache),ref)
        chunk = attn.prefill_chunk(x[4:],layer,pos[4:],slots[4:],slots[:4],cache)
        torch.testing.assert_close(chunk,ref[4:])
        desc = SimpleNamespace(past_slots=tuple(slots[:4].tolist()),write_slots=tuple(slots[4:].tolist()),
                               start=4,token_ids=(1,2,3))
        batch = TorchBatchPrefill([desc],'cpu')
        torch.testing.assert_close(attn.prefill_chunk(x[4:],layer,pos[4:],slots[4:],slots[:4],cache,batch),ref[4:])
        out = attn(x[-1:],layer,pos[-1:],slots[-1:],slots[None,:],torch.tensor([7]),cache)
        torch.testing.assert_close(out,ref[-1:])
    cache.close()
