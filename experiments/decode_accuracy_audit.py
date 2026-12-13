"""TP4 controlled operator substitutions and same-input FP64 diagnostics."""
import argparse
import json
import os
from pathlib import Path
from types import MethodType
import torch
import torch.distributed as dist
import triton
from ember.distributed.collective import Collective
from ember.models.qwen3_tp import load_qwen3_tp
from ember.models.decode_kernels import _prepare, _attend
from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.graphs.graph_manager import GraphManager
from ember.execution.prefill_attention import PagedChunkAttention
from ember.scheduling.scheduler import StepPlan, TokenTask


def metric(x,y):
    a,b=x.double(),y.double();e=a-b
    return dict(nrmse=(e.square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-30)).item(),
                maxabs=e.abs().max().item(),different=int((x!=y).sum().item()),count=x.numel())


def prepare_fused(a,qkv,positions,slots,key,value):
    q=torch.empty((qkv.shape[0],a.num_heads,a.head_dim),device='cuda',dtype=qkv.dtype)
    _prepare[(qkv.shape[0],a.num_heads+a.num_kv_heads)](qkv,a.q_norm.weight,a.k_norm.weight,a.inv_freq,
        positions,slots,q,key,value,a.num_heads,a.num_kv_heads,a.head_dim,a.q_norm.eps,qkv.stride(0),
        num_warps=4,enable_fp_fusion=False)
    return q


def attend_fused(a,q,key,value,contexts,lengths):
    out=torch.empty_like(q)
    _attend[(q.shape[0],a.num_heads)](q,key,value,contexts,lengths,out,a.num_heads,a.num_kv_heads,
        a.head_dim,contexts.shape[1],triton.next_power_of_2(contexts.shape[1]),num_warps=4)
    return out


def prepare_old(a,qkv,positions):
    batch=qkv.shape[0];q,k,v=qkv.split(a.widths,-1)
    q=a.q_norm(q.reshape(batch,a.num_heads,a.head_dim))
    k=a.k_norm(k.reshape(batch,a.num_kv_heads,a.head_dim))
    q,k=a._rope(q,k,positions)
    return q,k,v.reshape(batch,a.num_kv_heads,a.head_dim)


def reference_prepare(a,qkv,positions):
    def one(x,w,heads):
        x=x.reshape(-1,heads,a.head_dim).double()
        z=(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+a.q_norm.eps)*w.double()).bfloat16().double()
        phase=positions.double()[:,None]*a.inv_freq.double()[None,:]
        phase=torch.cat((phase,phase),-1)[:,None,:]
        partner=torch.cat((-z[...,a.head_dim//2:],z[...,:a.head_dim//2]),-1)
        return (z*phase.cos()+partner*phase.sin()).bfloat16()
    q,k,_=qkv.split(a.widths,-1)
    return one(q,a.q_norm.weight,a.num_heads),one(k,a.k_norm.weight,a.num_kv_heads)


def component_check(a,qkv,positions,slots,contexts,lengths,cache,layer,attention):
    q,k,v=prepare_old(a,qkv,positions)
    nk,nv=cache.key[layer].clone(),cache.value[layer].clone()
    nq=prepare_fused(a,qkv,positions,slots,nk,nv)
    rq,rk=reference_prepare(a,qkv,positions)
    old=attention.run(q,cache.paged(layer))
    new=attend_fused(a,q,cache.key[layer],cache.value[layer],contexts,lengths)
    n=int(lengths[0]);keys=cache.key[layer][contexts[0,:n]].repeat_interleave(a.num_heads//a.num_kv_heads,1).double()
    values=cache.value[layer][contexts[0,:n]].repeat_interleave(a.num_heads//a.num_kv_heads,1).double()
    scores=torch.einsum('bhd,chd->bhc',q.double(),keys)/a.head_dim**.5
    ref=torch.einsum('bhc,chd->bhd',scores.softmax(-1),values).bfloat16()
    return dict(layer=layer,q_old=metric(q,rq),q_new=metric(nq,rq),k_old=metric(k,rk),
        k_new=metric(nk[slots],rk),v_new=metric(nv[slots],v),
        attention_old=metric(old,ref),attention_new=metric(new,ref))


def main():
    p=argparse.ArgumentParser();p.add_argument('--oracle',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();rank=int(os.environ['RANK']);torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False;dist.init_process_group('gloo')
    args.output.mkdir(parents=True,exist_ok=True)
    data=json.loads((args.oracle/'cases.json').read_text())
    c=Collective(dist.group.WORLD,64*5120,fastpath=True,gather_capacity=4*37984,push_reduce=True)
    model=load_qwen3_tp('/home/kanascale/models/Qwen3-32B',c,decode_fastpath=True)
    cache=PagedKVStore(CacheGeometry(64,32,16,2,128),device='cuda',dtype=torch.bfloat16)
    c.prepare();push=c.push;chunks=PagedChunkAttention()
    # Finite random/cancellation/zero inputs, same operands, independent FP64 sum.
    with torch.cuda.stream(c.stream),torch.inference_mode():
        gen=torch.Generator(device='cuda');gen.manual_seed(832)
        operands=torch.randn(4,32768,device='cuda',dtype=torch.bfloat16,generator=gen)
        operands[:,::7]=0;operands[1,1::7]=-operands[0,1::7]
        ref=operands.double().sum(0).bfloat16()
        c.push=None;old=c.all_reduce(operands[rank]);c.push=push;new=c.all_reduce(operands[rank])
        c.stream.synchronize()
        communication={'old':metric(old,ref),'new':metric(new,ref),'new_vs_old':metric(new,old)}
    results={};components=[];layer_outputs={}
    for variant in ('legacy','push_only','prepare_only','attention_only','full'):
        prep=variant in ('prepare_only','full');attend=variant in ('attention_only','full')
        c.push=push if variant in ('push_only','full') else None
        collecting=[False]
        def forward(a,x,layer,positions,slots,contexts,lengths,cache,decode_attention=None):
            qkv=a.qkv_proj(x)
            if prep:
                q=prepare_fused(a,qkv,positions,slots,cache.key[layer],cache.value[layer])
            else:
                q,k,v=prepare_old(a,qkv,positions);cache.write(layer,slots,k,v)
            output=(attend_fused(a,q,cache.key[layer],cache.value[layer],contexts,lengths) if attend else
                    decode_attention.run(q,cache.paged(layer)))
            if collecting[0]:
                if variant=='legacy':
                    components.append(component_check(a,qkv,positions,slots,contexts,lengths,cache,layer,decode_attention))
                layer_outputs[layer]=x.detach().float().cpu()
            return a.o_proj(output.reshape(x.shape[0],-1))
        for layer in model.model.layers:layer.self_attn.forward=MethodType(forward,layer.self_attn)
        graphs=GraphManager(model,cache,max_batch=1,max_context=64,mode='native',
                            attention_backend='flashinfer',input_staging=True)
        graphs.capture_stream=c.stream;graphs.materialize({});entry=graphs.entries[1]
        variant_results={}
        with torch.cuda.stream(c.stream),torch.inference_mode():
            for name,case in data.items():
                tokens=case['tokens'];start=case['start'];prefix=tokens[:start+1]
                slots=tuple(range(16,16+len(prefix)));blocks=tuple(range(1,5))
                cache.key.zero_();cache.value.zero_()
                chunks.plan(past_slots=(),write_slots=slots,blocks=blocks,page_size=16,
                    num_qo_heads=16,num_kv_heads=2,head_dim=128,dtype=torch.bfloat16)
                logits=model.prefill_chunk(torch.tensor(prefix,device='cuda'),torch.tensor(slots,device='cuda'),
                    torch.empty(0,device='cuda',dtype=torch.long),cache,sample=True,prefill_attention=chunks)
                rows=[logits.float().cpu()]
                for position in range(start+1,len(tokens)):
                    context=tuple(range(16,17+position))
                    plan=StepPlan((TokenTask('audit',tokens[position],position,context[-1],context,position+1,False),))
                    graphs._fill(entry,plan,track_copy=False)
                    entry.context_slots.zero_();entry.context_slots[0,:len(context)]=torch.tensor(context,device='cuda')
                    entry.graph.replay();rows.append(entry.output[0].float().cpu())
                    if name=='baseline-load' and position==49 and variant in ('legacy','full'):
                        collecting[0]=True;graphs._forward(entry);c.stream.synchronize();collecting[0]=False
                        torch.save(layer_outputs,args.output/f'layers-{variant}-rank{rank}.pt');layer_outputs={}
                variant_results[name]=torch.stack(rows)
                print(rank,variant,name,'done',flush=True)
            c.stream.synchronize()
        if rank==0:torch.save(variant_results,args.output/f'{variant}.pt')
        entry.graph.reset();entry.graph=None;graphs.entries.clear()
        results[variant]=True
    (args.output/f'components-rank{rank}.json').write_text(json.dumps({'communication':communication,'layers':components},indent=2))
    c.push=push;c.close();dist.destroy_process_group()


if __name__=='__main__':main()
