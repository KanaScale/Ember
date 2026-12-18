"""Native CPU CLIP encoding and image prompts, isolated from text workers."""
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path


def preprocess(data, cfg, size):
    import torch
    from PIL import Image

    with Image.open(BytesIO(data)) as src:
        if src.width * src.height > 32_000_000:
            raise ValueError('image exceeds 32 megapixels')
        image = src.convert('RGB')
    mean = cfg.get('image_mean', [0.48145466, 0.4578275, 0.40821073])
    std = cfg.get('image_std', [0.26862954, 0.26130258, 0.27577711])
    if cfg.get('do_pad', False):
        width = max(image.size)
        square = Image.new('RGB', (width, width), tuple(int(x * 255) for x in mean))
        square.paste(image, ((width - image.width) // 2, (width - image.height) // 2))
        image = square
    if cfg.get('do_resize', True):
        dims = cfg.get('size', {'shortest_edge': size})
        if 'shortest_edge' in dims:
            shortest = dims['shortest_edge']
            shape = tuple(x * shortest // min(image.size) for x in image.size)
        else:
            shape = dims['width'], dims['height']
        if max(shape) > 8192:
            raise ValueError('image aspect ratio is too large')
        image = image.resize(shape, cfg.get('resample', 3))
    if cfg.get('do_center_crop', True):
        left, top = (image.width - size) // 2, (image.height - size) // 2
        image = image.crop((left, top, left + size, top + size))
    if image.size != (size, size):
        raise ValueError('image geometry differs from the prepared CLIP resolution')
    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(size, size, 3).float()
    if cfg.get('do_rescale', True):
        pixels.mul_(cfg.get('rescale_factor', 1 / 255))
    if cfg.get('do_normalize', True):
        pixels.sub_(torch.tensor(mean)).div_(torch.tensor(std))
    return pixels.permute(2, 0, 1)


def encode_pixels(pixels, settings, weights):
    """Apply the selected CLIP prefix and the original two-layer LLaVA projector."""
    import torch
    import torch.nn.functional as F

    c = settings['vision']
    heads, dim = c['num_attention_heads'], c['hidden_size']

    def norm(name, x):
        return F.layer_norm(x, (dim,), weights[name + '.weight'], weights[name + '.bias'],
                            c.get('layer_norm_eps', 1e-5))

    def linear(name, x):
        return F.linear(x, weights[name + '.weight'], weights.get(name + '.bias'))

    x = F.conv2d(pixels, weights['embeddings.patch_embedding.weight'], stride=c['patch_size'])
    cls = weights['embeddings.class_embedding'].expand(len(pixels), 1, -1)
    x = torch.cat((cls, x.flatten(2).transpose(1, 2)), dim=1)
    x = norm('pre_layrnorm', x + weights['embeddings.position_embedding.weight'])
    for i in range(settings['end']):
        prefix = f'encoder.layers.{i}.'
        h = norm(prefix + 'layer_norm1', x)
        q, k, v = (linear(prefix + 'self_attn.' + name + '_proj', h)
                   .reshape(len(h), -1, heads, dim // heads).transpose(1, 2) for name in 'qkv')
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(h)
        x = x + linear(prefix + 'self_attn.out_proj', attn)
        h = linear(prefix + 'mlp.fc1', norm(prefix + 'layer_norm2', x))
        h = F.gelu(h) if c.get('hidden_act') == 'gelu' else h * torch.sigmoid(h * 1.702)
        x = x + linear(prefix + 'mlp.fc2', h)
    if settings['strategy'] == 'default':
        x = x[:, 1:]
    x = linear('projector.linear_1', x)
    x = F.gelu(x) if settings['activation'] == 'gelu' else F.silu(x)
    return linear('projector.linear_2', x)


def check_encoder(desc, settings, weights):
    import torch
    size = settings['vision']['image_size']
    with torch.inference_mode():
        y = encode_pixels(torch.zeros(1, 3, size, size), settings, {k:v.float() for k,v in weights.items()})
    if y.shape != (1, desc['patches'], desc['width']) or not torch.isfinite(y).all():
        raise ValueError('CLIP projector is incompatible with the decoder')


def load_encoder(model, desc):
    from safetensors.torch import load_file
    root = Path(model) / 'vision'
    data = (root / 'vision.json').read_bytes()
    if sha256(data).hexdigest() != desc['encoder']:
        raise ValueError('vision plan differs from the decoder')
    settings = json.loads(data)
    file = root / 'clip.safetensors'
    with file.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != settings['checksum']:
            raise ValueError('vision checkpoint checksum mismatch')
    return settings, {k:v.float() for k,v in load_file(str(file), device='cpu').items()}
