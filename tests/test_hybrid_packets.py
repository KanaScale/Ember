"""Mixed prefix lengths, exact batch tails and causal chunk packets."""
import pytest
import torch
from types import SimpleNamespace

from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.cache.recurrent import RecurrentPlan, RecurrentState
from ember.execution.text_execution import TaskExecution
from ember.models.qwen3_5 import Qwen35Text


def small_model():
    p = RecurrentPlan((0,), 4, 0, 1, 2, 4, 4, 3, 'float32')
    cfg = dict(layer_types=['linear_attention','full_attention'], num_hidden_layers=2, head_dim=4,
               linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=4,
               linear_value_head_dim=4, linear_conv_kernel_dim=3, rms_norm_eps=1e-6,
               tie_word_embeddings=True, rope_parameters=dict(rope_type='default',rope_theta=10000,
                                                              partial_rotary_factor=1.))
    torch.manual_seed(37)
    def w(*shape):
        return torch.randn(*shape)*.2
    weights = {'embed_tokens.weight': w(32, 8), 'norm.weight': w(8)}
    for i in range(2):
        for k in ('input_layernorm','post_attention_layernorm'):
            weights[f'layers.{i}.{k}.weight'] = w(8)
        for k in ('gate','up','down'):
            weights[f'layers.{i}.mlp.{k}_proj.weight'] = w(8,8)
    for name, shape in {'in_proj_qkv.weight':(16,8),'in_proj_z.weight':(8,8),'in_proj_a.weight':(2,8),
                        'in_proj_b.weight':(2,8),'A_log':(2,),'dt_bias':(2,),'conv1d.weight':(16,1,3),
                        'norm.weight':(4,),'out_proj.weight':(8,8)}.items():
        weights['layers.0.linear_attn.'+name] = w(*shape)
    for k in 'qkvo':
        weights[f'layers.1.self_attn.{k}_proj.weight'] = w(dict(q=16,k=4,v=4,o=8)[k],8)
    for k in 'qk':
        weights[f'layers.1.self_attn.{k}_norm.weight'] = w(4)
    return Qwen35Text(cfg, weights, p)


@pytest.mark.parametrize('short',[0,8])
@torch.inference_mode()
def test_mixed_lengths_and_shuffled_decode(short):
    model = small_model()
    def runtime():
        return (PagedKVStore(CacheGeometry(1,18,4,1,4),device='cpu',dtype=torch.float32),
                RecurrentState(model.plan,'cpu'))
    cache, state = runtime()
    ref, base = runtime()
    config = SimpleNamespace(device='cpu',max_batch=4,max_context=16)
    e = TaskExecution(config,model,dict(hybrid_shapes=dict(max_chunk=8,short=short,page=4,decode=[1,2,4],prefill=[2,4,8])),cache,state)
    e.entry, e.calls = None, dict(prefill=0,decode=0)
    tasks, expected = [], {}
    for i, n in enumerate((7, 8, 5, 3)):
        state.acquire(i)
        base.acquire(i)
        slots = tuple(range(4+16*i,4+16*i+n+1))
        prompt = tuple(range(1,n+1))
        got = e.prefill(SimpleNamespace(request_id=i,start=0,token_ids=prompt,
                        write_slots=slots[:-1],past_slots=(),sample=True))
        y = model.forward_chunk(i,torch.tensor(prompt),torch.tensor(slots[:-1]),
                    torch.empty(0,dtype=torch.long),ref,base)
        assert got == y.argmax().item()
        task = SimpleNamespace(request_id=i,token_id=got,write_slot=slots[-1],position=n,context_slots=slots)
        tasks.append(task)
        if i != 2:
            expected[i] = int(model.forward_chunk(i,torch.tensor([got]),torch.tensor(slots[-1:]),
                              torch.tensor(slots[:-1]),ref,base).argmax())
    assert e.decode_batch([tasks[3],tasks[0],tasks[1]],{}) == expected
    assert state.position == base.position
    torch.testing.assert_close(state.matrix,base.matrix)
    torch.testing.assert_close(state.history,base.history)
    torch.testing.assert_close(cache.key,ref.key)
    torch.testing.assert_close(cache.value,ref.value)


def test_compact_page_boundaries():
    from ember.execution.context_packet import ContextPackets
    shapes = ContextPackets(SimpleNamespace(max_context=8192,max_batch=4),
                            dict(max_chunk=8,short=512,page=16,decode=[1,2,4],prefill=[2,4,8]))
    assert shapes.width(shapes.select(4,512))==4*(5+32)
    assert shapes.width(shapes.select(4,513))==4*(5+512)
    p,meta,pages=shapes.allocate(shapes.select(12,41))
    # The eight prefill rows share exactly one table, including a partial tail.
    assert meta.shape==(8,5) and pages.shape==(1,32)
    slots=tuple(range(48,64))+tuple(range(16,32))+tuple(range(80,89))
    shapes.fill(pages[0],slots)
    assert pages[0,:4].tolist()==[48,16,80,0]
