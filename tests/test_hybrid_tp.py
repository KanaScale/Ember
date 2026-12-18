from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
import pytest
import torch
from ember.cache.recurrent import RecurrentPlan,RecurrentState
from ember.cache.kv_cache import CacheGeometry,PagedKVStore
from ember.models.qwen3_5 import Qwen35Text
from ember.weights.hybrid_slices import ranges,load_local
from tests.test_hybrid_packets import small_model


@pytest.mark.parametrize('kv',[1,2])
def test_head_shards(kv):
    w=small_model().weights.copy()
    cfg=dict(layer_types=['linear_attention','full_attention'], num_hidden_layers=2, head_dim=4, num_attention_heads=4,num_key_value_heads=kv,
             linear_num_key_heads=2,linear_num_value_heads=4,linear_key_head_dim=4,linear_value_head_dim=4,
             linear_conv_kernel_dim=3,rms_norm_eps=1e-6,tie_word_embeddings=True,
             rope_parameters=dict(rope_type='default',rope_theta=10000,partial_rotary_factor=1.))
    for name,t in list(w.items()):
        if 'linear_attn.' in name and not name.endswith('norm.weight') or 'self_attn.' in name and 'proj' in name:
            if kv==1 and name.endswith(('k_proj.weight','v_proj.weight')):
                continue
            shape=list(t.shape)
            shape[1 if name.endswith(('o_proj.weight','out_proj.weight')) else 0]*=2
            w[name]=torch.randn(*shape)*.2
    barrier=Barrier(2,timeout=15)
    values=[None,None]
    def run(rank):
        def add(x):
            values[rank]=x
            barrier.wait()
            result=values[0]+values[1]
            barrier.wait()
            return result
        tp=1 if rank is None else 2
        p=RecurrentPlan.from_config(cfg,1,1,tp=tp,dtype='float32')
        weights={k:load_local(t,ranges(k,t.shape,cfg,rank or 0,tp)) for k,t in w.items()}
        m=Qwen35Text(cfg,weights,p,SimpleNamespace(world_size=tp,all_reduce=add) if tp>1 else None)
        s=RecurrentState(p,'cpu')
        s.acquire('a')
        cache=PagedKVStore(CacheGeometry(1,4,4,max(1,kv//tp),4),device='cpu',dtype=torch.float32)
        slots=torch.arange(4,9)
        first=m.forward_chunk('a',torch.tensor([4,2,1]),slots[:3],slots[:0],cache,s,all_logits=True)
        s.checkpoint('a',(4,2,1))
        second=m.forward_chunk('a',torch.tensor([3,8]),slots[3:],slots[:3],cache,s,all_logits=True)
        s.resume('a',(4,2,1))
        torch.testing.assert_close(second,m.forward_chunk('a',torch.tensor([3,8]),slots[3:],slots[:3],cache,s,all_logits=True))
        return torch.cat([first,second])
    ref=run(None)
    with ThreadPoolExecutor(2) as pool:
        for out in pool.map(run,range(2)):
            torch.testing.assert_close(out,ref,atol=1e-5,rtol=1e-5)
