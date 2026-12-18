"""Offline W8A16 row scales for routed experts. Leave routers and attention intact."""
import json
from pathlib import Path
import shutil
import sys


def quantize(tensor):
    import torch
    x = tensor.float()
    scales = (x.abs().amax(1,keepdim=True)/127).clamp_min_(1e-30).bfloat16()
    return x.div_(scales).round_().clamp_(-127,127).add_(128).byte(), scales


def prepare(source, output):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from .expert_slices import EXPERT_KEY
    from .packed_weights import _source
    raw = json.loads((source/'config.json').read_bytes())
    from ember.models.adapter import has_experts
    if not has_experts(None,raw['model_type']) or raw.get('quantization_config') or 'ember_experts' in raw:
        raise ValueError('expected an unquantized expert checkpoint')
    output.mkdir(exist_ok=False)
    layout = dict(version=1, format='int8', scale='bf16-output-row', zero=128)
    raw['ember_experts'] = layout
    index = {}
    total = original = packed = count = 0
    for path in sorted(source.glob('*.safetensors')):
        tensors = {}
        with safe_open(path,framework='pt') as src:
            for name in src.keys():
                w = src.get_tensor(name)
                if EXPERT_KEY.fullmatch(name):
                    q, scale = quantize(w)
                    tensors[name], tensors[name.removesuffix('weight')+'scale'] = q, scale
                    original += w.nbytes
                    packed += q.nbytes + scale.nbytes
                    count += 1
                else:
                    tensors[name] = w
            save_file(tensors,output/path.name,metadata={'format':'pt'})
            index.update(dict.fromkeys(tensors,path.name))
            total += sum(t.nbytes for t in tensors.values())
        print(path.name,count,flush=True)
    for name in ('tokenizer_config.json','tokenizer.json','generation_config.json','vocab.json',
                 'merges.txt','chat_template.jinja','LICENSE'):
        if (source/name).exists():
            shutil.copyfile(source/name,output/name)
    (output/'model.safetensors.index.json').write_text(json.dumps(dict(metadata=dict(total_size=total),weight_map=index)))
    (output/'expert-plan.json').write_text(json.dumps(dict(layout=layout,source=_source(source),
        original=original,packed=packed,count=count,total=total),indent=2))
    (output/'config.json').write_text(json.dumps(raw,indent=2))


if __name__=='__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
