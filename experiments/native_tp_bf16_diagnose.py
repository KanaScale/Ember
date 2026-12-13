"""Fixed-input operator ablations, isolated from production engine configuration."""
import argparse
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import types

import torch
import torch.distributed as dist

from experiments.native_tp_llama_acceptance import precision, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('operators','accumulation'), default='operators')
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group('gloo')
    if rank == 0:
        args.output.mkdir()
    dist.barrier()
    fixture = json.loads((args.prior/'job/oracle/fixtures.json').read_text())
    truth = torch.load(args.prior/'job/oracle/fp32.pt',weights_only=True)[:,:1]
    # Independent layer outputs at the previously worst input position.
    trace_ids = fixture['inputs'][0]+fixture['targets'][0][:17]
    if rank == 0:
        from transformers import AutoModelForCausalLM
        reference = AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.float32,
            attn_implementation='eager',local_files_only=True).eval().cuda()
        traces, hooks = {}, []
        for i,layer in enumerate(reference.model.layers):
            for name in ('input_layernorm','post_attention_layernorm'):
                key=f'{i}.{name}'
                hooks.append(getattr(layer,name).register_forward_hook(
                    lambda module,inputs,output,key=key:traces.update({key:output[0,-1].float().detach().cpu()})))
        with torch.inference_mode():
            reference(torch.tensor([trace_ids],device='cuda'),use_cache=False)
        for hook in hooks:hook.remove()
        torch.save(traces,args.output/'reference-layers.pt')
        del reference
        gc.collect();torch.cuda.empty_cache()
    dist.barrier()
    from ember.distributed.collective import Collective
    from ember.distributed.config import ParallelConfig
    from ember.models.adapter import model_adapter
    from ember.models.dense import RMSNorm, Attention
    from ember.models.dense_tp import FusedRMSNorm
    import ember.models.tp_fastpath as fast
    from ember.cache.kv_cache import CacheGeometry, PagedKVStore
    from ember.execution.execution_plan import DecodeExecutionPlan, PrefillExecutionPlan
    from ember.graphs.graph_manager import GraphManager
    from ember.scheduling.scheduler import ChunkPlan
    from experiments.native_tp_prefill_numerics import workload_check
    config = ParallelConfig(args.model,world_size=4,max_batch=16,max_context=64,num_blocks=40,
                      prefill_chunk_size=128,decode_fastpath=True)
    collective = Collective(dist.group.WORLD,144*2048,torch.bfloat16,
                              fastpath=True,gather_capacity=16*32000)
    adapter = model_adapter(config,json.loads((Path(args.model)/'config.json').read_text()))
    model = adapter.create_model(collective,torch.bfloat16,deferred=False)
    collective.prepare()
    precise = Collective(dist.group.WORLD,144*2048,torch.float32,fastpath=True)
    precise.stream = collective.stream
    precise.prepare()
    cache = PagedKVStore(CacheGeometry(22,40,16,1,64),device='cuda',dtype=torch.bfloat16)
    original_norm, original_add = FusedRMSNorm.forward, fast.add_norm
    original_linear = collective.linear_reduce
    report = {}
    variants = (('baseline','unfused_norm','torch_rope','unfused_activation','fp32_reduce','torch_attention')
                if args.stage=='operators' else ('no_reduced_accum','fp32_residual','fp32_row_gemm'))
    reduced_accum = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    for variant in variants:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False if variant=='no_reduced_accum' else reduced_accum
        FusedRMSNorm.forward = RMSNorm.forward if variant=='unfused_norm' else original_norm
        fast.add_norm = (lambda value,residual,norm,fused:original_add(value,residual,norm,False)) if variant=='unfused_norm' else original_add
        if variant=='fp32_residual':
            def accurate_add(value,residual,norm,fused):
                residual = residual.float()+value.float()
                normalized = residual*torch.rsqrt(residual.square().mean(-1,keepdim=True)+norm.eps)
                return (normalized*norm.weight.float()).to(value.dtype),residual
            fast.add_norm = accurate_add
        for layer in model.model.layers:
            layer.self_attn.fused = variant!='torch_rope'
            layer.mlp.fused = variant!='unfused_activation'
        def accurate_linear(self,value,weight):
            local = (torch.mm(value.reshape(-1,value.shape[-1]),weight.t(),out_dtype=torch.float32)
                     if variant=='fp32_row_gemm' else torch.nn.functional.linear(value,weight))
            return precise.all_reduce(local.float()).to(value.dtype)
        collective.linear_reduce = types.MethodType(accurate_linear,collective) if variant in ('fp32_reduce','fp32_row_gemm') else original_linear
        active = replace(config,attention='torch') if variant=='torch_attention' else config
        prefill = PrefillExecutionPlan(model,cache,collective.stream,active,rank)
        traces,hooks={},[]
        if rank==0:
            for i,layer in enumerate(model.model.layers):
                for module,name in ((layer.self_attn.qkv_proj,'input_layernorm'),(layer.mlp.gate_up_proj,'post_attention_layernorm')):
                    key=f'{i}.{name}'
                    hooks.append(module.register_forward_pre_hook(
                        lambda module,inputs,key=key:traces.update({key:inputs[0][-1].float().detach().clone()})))
        slots=tuple(range(16,16+len(trace_ids)))
        with torch.cuda.stream(collective.stream),torch.inference_mode():
            prefill(ChunkPlan('trace',0,tuple(trace_ids),slots,(),True),(1,2,3),logits_required=True)
        collective.stream.synchronize()
        for hook in hooks:hook.remove()
        if rank==0:
            traces={k:v.cpu() for k,v in traces.items()}
            torch.save(traces,args.output/f'{variant}-layers.pt')
        execution=DecodeExecutionPlan(model,cache,max_context=64,attention_backend=active.attention,
            input_staging=True,resource_providers=(collective.pointers,))
        graphs=GraphManager(model,cache,max_batch=16,max_context=64,mode='native',
            attention_backend=active.attention,input_staging=True,execution=execution)
        graphs.capture_stream=collective.stream
        graphs.materialize({})
        path=args.output/f'{variant}.pt'
        diagnostic=workload_check(model,cache,prefill,collective,[fixture['inputs'][0]]*16,
            graphs,[fixture['targets'][0]]*16,str(path))
        if rank==0:
            values=torch.load(path,weights_only=True)
            reference_traces=torch.load(args.output/'reference-layers.pt',weights_only=True)
            report[variant]=dict(diagnostic=diagnostic,
                precision={k:precision(v,truth) for k,v in values.items()},
                layers={k:precision(v,reference_traces[k]) for k,v in traces.items()})
            write(args.output/'summary.json',report)
            print(variant,report[variant]['precision'],flush=True)
        del graphs,execution,prefill
        gc.collect();torch.cuda.empty_cache()
        dist.barrier()
    dist.destroy_process_group()


if __name__=='__main__':
    main()
