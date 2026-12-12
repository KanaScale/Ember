"""EP reuses TP output projection while attention/embedding remain request-local."""
from types import SimpleNamespace
from unittest.mock import Mock,patch
import torch
from torch import nn
from safetensors.torch import save_file
from ember.models.tp_fastpath import EPVocabParallelModel
from ember.models.qwen3_moe import Qwen3MoeConfig
from ember.models.dense_tp import checkpoint_shards
from ember.tp_collective import TPCollective

def config():
    return Qwen3MoeConfig.from_dict(dict(model_type='qwen3_moe',vocab_size=32,hidden_size=8,
        intermediate_size=16,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,
        head_dim=4,num_experts=4,num_experts_per_tok=2,moe_intermediate_size=8,norm_topk_prob=True))

def test_decode_gathers_hidden_and_returns_own_row():
    collective=Mock(world_size=4,rank=2)
    m=EPVocabParallelModel(config(),collective)
    rows=torch.arange(32).reshape(4,1,8).float()
    m.model.forward=Mock(return_value=rows[2])
    collective.all_gather.return_value=rows
    m.lm_head.greedy=Mock(return_value=torch.tensor([11,12,13,14]))
    out=m(torch.tensor([1]),None,None,None,None,None,greedy=True)
    assert out.tolist()==[13]
    torch.testing.assert_close(m.lm_head.greedy.call_args.args[0],rows.flatten(0,1))
    assert not hasattr(m.model.embed_tokens,'collective')
    assert m.lm_head.weight.shape==(8,8)
    assert m.output_contract()['decode_hidden']=='rank-major-all-gather'

def test_prefill_uses_replicated_hidden_without_gather():
    collective=Mock(world_size=4,rank=1)
    m=EPVocabParallelModel(config(),collective)
    hidden=torch.randn(5,8)
    m.model.prefill_chunk=Mock(return_value=hidden)
    m.lm_head.greedy=Mock(return_value=torch.tensor([6,7]))
    m.prefill_batch(None,None,torch.tensor([],dtype=torch.long),None,None,torch.tensor([1,4]),greedy=True)
    collective.all_gather.assert_not_called()
    torch.testing.assert_close(m.lm_head.greedy.call_args.args[0],hidden[[1,4]])

def test_loader_shards_only_output_head(tmp_path):
    m=nn.Module();m.config=config();m.ep_vocab_shard=True
    m.model=nn.Module();m.model.embed_tokens=nn.Embedding(32,8);m.lm_head=nn.Linear(8,8,bias=False)
    weights={'model.embed_tokens.weight':torch.arange(256).reshape(32,8).float(),
             'lm_head.weight':torch.arange(256).reshape(32,8).float()+1000}
    save_file(weights,str(tmp_path/'model.safetensors'))
    parts={name:(tensor,padded) for name,rows,tensor,padded in checkpoint_shards(tmp_path,m,SimpleNamespace(rank=2,world_size=4),attention_tp_size=1)}
    torch.testing.assert_close(parts['model.embed_tokens.weight'][0],weights['model.embed_tokens.weight'])
    torch.testing.assert_close(parts['lm_head.weight'][0],weights['lm_head.weight'][16:24])
    assert not parts['model.embed_tokens.weight'][1] and parts['lm_head.weight'][1]

def test_fp32_candidate_bits_survive_bf16_gather_storage():
    c=object.__new__(TPCollective);c.world_size=4
    c.gather_buffer=torch.zeros(128,dtype=torch.bfloat16)
    c.gather_handle=SimpleNamespace(multicast_ptr=1);c.group=SimpleNamespace(group_name='test')
    candidate=torch.tensor([[1.125,151935.,0.,0.]])
    def gather(value,group,out):
        assert out.dtype==torch.float32
        for i in range(4):out[i:i+1].copy_(value)
    with patch.object(torch.ops.symm_mem,'multimem_all_gather_out',side_effect=gather):
        result=c.all_gather(candidate)
    c.gather_buffer.zero_()
    torch.testing.assert_close(result,candidate.expand(4,1,4),rtol=0,atol=0)

def test_prefill_plan_keeps_all_sharded_head_ranks_in_collective():
    from contextlib import nullcontext
    from ember.execution_plan import PrefillExecutionPlan
    for sharded in (False,True):
        for rank in range(4):
            m=SimpleNamespace(ep_vocab_shard=sharded,greedy_output=True,prefill_batch=Mock(),prefill_chunk=Mock())
            cfg=SimpleNamespace(decode_fastpath=False,prefill_chunk_size=128,attention='torch')
            cache=SimpleNamespace(key=torch.empty(0))
            plan=PrefillExecutionPlan(m,cache,None,cfg,rank)
            chunk=SimpleNamespace(token_ids=(9,10),write_slots=(1,2),past_slots=(),start=0,sample=True)
            with patch('torch.cuda.stream',return_value=nullcontext()),patch('ember.prefill_attention.TorchBatchPrefill'):
                plan.batch((chunk,),((0,),))
            rows=m.prefill_batch.call_args.args[-1].tolist()
            assert rows==([1] if sharded or rank==0 else [])
            step=Mock();step.prefill_inputs.return_value=(None,None,None,None,None)
            plan.step_resources=step
            with patch('torch.cuda.stream',return_value=nullcontext()):
                plan(chunk,(0,))
            assert m.prefill_chunk.call_args.kwargs['sample']==(sharded or rank==0)
