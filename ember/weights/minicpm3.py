"""Offline conversion for the public MiniCPM3-4B checkpoint. No model code is executed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):
            h.update(b)
    return h.hexdigest()


def convert(path, *, verify=False, expected_sha256=None):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from ember.models.minicpm3 import MiniCPM3Config

    model = path.parent
    config = MiniCPM3Config.from_directory(model)
    output = model/'model.safetensors'
    if not verify and any(model.glob('*.safetensors')):
        raise FileExistsError('use a fresh checkpoint directory or verify the existing conversion')
    original = digest(path)
    if expected_sha256 and original!=expected_sha256:
        raise ValueError('source SHA-256 mismatch')
    state = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if config.tie_word_embeddings and 'lm_head.weight' in state:
        if not torch.equal(state['lm_head.weight'],state['model.embed_tokens.weight']):
            raise ValueError('checkpoint contains two different tied weights')
        del state['lm_head.weight']
    weights = {name:value.contiguous() for name,value in state.items()
               if not name.endswith('.rotary_emb.inv_freq')}
    if not verify:
        with tempfile.TemporaryDirectory(dir=model) as tmp:
            data = Path(tmp)/output.name
            save_file(weights,data)
            output.hardlink_to(data)
    with safe_open(output,framework='pt',device='cpu') as f:
        if set(f.keys())!=set(weights):
            raise ValueError('safetensors keys differ from the original checkpoint')
        for name,t in weights.items():
            other = f.get_tensor(name)
            if t.dtype!=other.dtype or not torch.equal(t,other):
                raise ValueError('conversion changed '+name)
    return dict(source_sha256=original,model_sha256=digest(output),tensors=len(weights))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path,help='pytorch_model.bin next to config.json and tokenizer.json')
    parser.add_argument('--verify',action='store_true',help='check a previously converted file without writing')
    parser.add_argument('--sha256',help='expected source file SHA-256')
    args = parser.parse_args()
    print(json.dumps(convert(args.checkpoint,verify=args.verify,expected_sha256=args.sha256)))
