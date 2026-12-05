"""Independent FP32 and unsharded BF16 teacher-forced references; no timing."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from experiments.compare_native_engines import PROMPTS


def cases(tokenizer, summary):
    arms = json.loads(Path(summary).read_text())['arms']
    prompt = tokenizer.encode(PROMPTS['long'], add_special_tokens=True)
    result = {}
    for label in ('baseline-load','candidate-load'):
        output = next(a for a in arms if a['label']==label)['warmup']['requests'][0]['tokens']
        result[label] = {'tokens':prompt+output[:-1], 'start':len(prompt)-1, 'targets':output}
    for i,text in enumerate([
        'Explain why the sky appears blue during the day and red at sunset.',
        'Calculate carefully: 17 times 23 equals 391. Now explain how to check the answer.',
        'Write a Python function that returns the largest element in a non-empty list of integers.',
        '机器学习模型的推理过程包括预填充和解码。请解释二者的区别。',
    ]):
        tokens=tokenizer.encode(text,add_special_tokens=True)
        result[f'control-{i}']={'tokens':tokens,'start':max(0,len(tokens)-8),'targets':None}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--summary',required=True)
    p.add_argument('--bf16-only',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True)
    torch.backends.cuda.matmul.allow_tf32=False
    directory='/home/kanascale/models/Qwen3-32B'
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True)
    data=cases(tokenizer,args.summary)
    (args.output/'cases.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    model=AutoModelForCausalLM.from_pretrained(directory,dtype=torch.bfloat16 if args.bf16_only else torch.float32,
        local_files_only=True,attn_implementation='eager').eval()
    model.model.embed_tokens.to('cuda:0');model.model.rotary_emb.to('cuda:0')
    def move(value,device):
        if isinstance(value,torch.Tensor):return value.to(device)
        if isinstance(value,tuple):return tuple(move(x,device) for x in value)
        if isinstance(value,dict):return {k:move(v,device) for k,v in value.items()}
        return value
    for index,layer in enumerate(model.model.layers):
        device=f'cuda:{index*4//len(model.model.layers)}';layer.to(device)
        def hook(module,positional,kwargs,device=device):return move(positional,device),move(kwargs,device)
        layer.register_forward_pre_hook(hook,with_kwargs=True)
    model.model.norm.to('cuda:3');model.lm_head.to('cuda:3')
    with torch.inference_mode():
        # Separate loads preserve Transformers' FP32 RoPE buffers. Calling
        # model.to(bfloat16) would also truncate non-parameter frequencies.
        for label in (['bf16'] if args.bf16_only else ['fp32']):
            (args.output/(label+'-identity.json')).write_text(json.dumps({
                'parameter_dtype':str(next(model.parameters()).dtype),
                'rope_frequency_dtype':str(model.model.rotary_emb.inv_freq.dtype),
                'direct_load':True},indent=2))
            results={}
            for name,case in data.items():
                logits=model(torch.tensor([case['tokens']],device='cuda:0'),use_cache=False).logits[0]
                results[name]=logits[case['start']:].float().cpu()
                print(label,name,'done',flush=True)
            torch.save(results,args.output/(label+'.pt'))


if __name__=='__main__':main()
