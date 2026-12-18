"""Additional CPU/GPU checks on the native graph entry point, outside timings."""
from pathlib import Path
from experiments.feature_validation import OUT, PREV, read, write


def prepare_adapter():
    import torch
    from safetensors.torch import save_file
    from ember.weights.lora import prepare
    torch.manual_seed(239)
    raw = OUT/'rank2'
    raw.mkdir()
    write(raw/'adapter_config.json',dict(peft_type='LORA',r=2,lora_alpha=2,bias='none'))
    tensors = {}
    for name, rows, cols in [('q',8192,5120),('v',1024,5120),('o',5120,8192)]:
        key = 'base_model.model.model.layers.0.self_attn.'+name+'_proj.lora_'
        tensors[key+'A.weight'] = torch.randn(2, cols)*.05
        tensors[key+'B.weight'] = torch.randn(rows,2)*.05
    save_file(tensors,raw/'adapter_model.safetensors')
    print(prepare(read(PREV/'config.json')['model'],raw,OUT/'lora'),flush=True)


def kernel_checks():
    import torch
    from ember.models.weight_only_kernel import linear
    from ember.models.weight_only import unpack
    torch.manual_seed(170)
    results=[]
    for kind in ('int4','int8','awq'):
        for m in (1,64,129):
            x=torch.randn(m,256,device='cuda',dtype=torch.bfloat16)
            w=torch.randint(256,(192,256 if kind=='int8' else 128),device='cuda',dtype=torch.uint8)
            scales=torch.rand(192,2,device='cuda',dtype=torch.bfloat16)*.04
            z=torch.randint(16,(192,2),device='cuda',dtype=torch.uint8) if kind=='awq' else None
            y=linear(x,w,scales,z,128,kind=='int8')
            ref=torch.nn.functional.linear(x,unpack(w,scales,z,kind,128,x.dtype))
            torch.testing.assert_close(y,ref,atol=.005,rtol=.009)
            results.append(dict(format=kind,rows=m,maximum=float((y-ref).abs().max())))
    return results


def check(folder):
    from ember.distributed.engine import DistributedEngine
    from ember.distributed.config import ParallelConfig
    from experiments.startup_fairness import digest
    cfg=ParallelConfig(**read(folder/'config.json'))
    engine=DistributedEngine(cfg)
    from time import perf_counter_ns
    write(folder/'marks.json',dict(ready=perf_counter_ns()))
    try:
        engine.tokenizer.eos_token_id=None
        tokens=engine.tokenizer.encode('Explain how memory allocation works.')
        def check_logits():
            reports=engine.teacher_logits(tokens)
            return digest(str(reports[0]['logits']))
        base=check_logits()
        prompt = read(folder/'prompts.json')[0]
        first=engine.generate(prompt,32)['token_ids']
        on=engine.set_lora(OUT/'lora')
        active=check_logits()
        second=engine.generate(prompt,32)['token_ids']
        off=engine.set_lora()
        original=check_logits()
        third=engine.generate(prompt,32)['token_ids']
        assert base==original!=active and first==third
        write(folder/'tokens.json',[first,second,third])
        write(folder/'adapter.json',dict(base=base,active=active,restored=original,on=on,off=off))
    finally:
        engine.close()
        write(folder/'engine.json',engine.execution_stats())
    write(folder/'kernels.json',kernel_checks())


if __name__=='__main__':
    import sys
    if len(sys.argv)==1:
        prepare_adapter()
    else:
        check(Path(sys.argv[1]))
