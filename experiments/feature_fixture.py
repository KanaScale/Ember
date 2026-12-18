"""CPU-only controlled CLIP fixture for the real Qwen3 projection width."""
import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/runs/features-20261216'


def main():
    import torch
    from transformers import CLIPVisionConfig, CLIPVisionModel
    from ember.weights.vision import plan, save_vision
    from types import SimpleNamespace
    from ember.vision import load_encoder, encode_pixels, preprocess
    from PIL import Image
    from hashlib import sha256
    torch.manual_seed(271828)
    root = RUN/'q4'
    target = RUN/'q4v'
    target.mkdir()
    for f in root.iterdir():
        if f.name != 'config.json':
            (target/f.name).symlink_to(f.resolve())
    cfg = json.loads((root/'config.json').read_bytes())
    width = cfg['hidden_size']
    c = CLIPVisionConfig(image_size=32, patch_size=8, hidden_size=64, num_attention_heads=4,
                         num_hidden_layers=2, intermediate_size=128)
    vision = CLIPVisionModel(c).eval()
    proj = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, width))
    desc, settings = plan(c.to_dict(), {}, width)
    weights = {}
    for name, tensor in vision.state_dict().items():
        name = name.removeprefix('vision_model.')
        if not name.startswith(('encoder.layers.1.', 'post_layernorm.')):
            weights[name] = tensor
    for i, layer in enumerate([proj[0], proj[2]], 1):
        weights.update({f'projector.linear_{i}.' + k:v for k, v in layer.state_dict().items()})
    save_vision(SimpleNamespace(root=target), desc, settings, weights)
    cfg['ember_vision'] = desc
    (target/'config.json').write_text(json.dumps(cfg, sort_keys=True))
    settings, weights = load_encoder(target, desc)
    result = {}
    for color in ('red','blue'):
        path = RUN/(color+'.png')
        Image.new('RGB', (32,32), color).save(path)
        x = preprocess(path.read_bytes(), settings['processor'], 32)[None]
        with torch.inference_mode():
            ref = proj(vision(x, output_hidden_states=True).hidden_states[-2][:,1:])
            actual = encode_pixels(x, settings, weights)
        torch.testing.assert_close(actual, ref, atol=2e-6, rtol=1e-5)
        result[color] = dict(max_error=float((actual-ref).abs().max()),
                             hash=sha256(actual.contiguous().numpy().tobytes()).hexdigest())
    assert not torch.cuda.is_initialized()
    print(result)
    (RUN/'vision-cpu.json').write_text(json.dumps(result))


if __name__ == '__main__':
    main()
