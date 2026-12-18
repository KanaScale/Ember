"""Split a local LLaVA checkpoint into Ember decoder and CPU CLIP assets."""
import argparse
import json
from pathlib import Path
from hashlib import sha256

from .prepare import Writer, read, sources


def plan(vision, processor, width, *, layer=-2, strategy='default', activation='gelu', max_images=1):
    if (vision.get('model_type', 'clip_vision_model') != 'clip_vision_model'
            or vision.get('num_channels', 3) != 3 or type(layer) is not int
            or strategy not in ('default', 'full') or max_images < 1):
        raise ValueError('expected fixed-resolution CLIP RGB with one selected layer')
    depth = vision['num_hidden_layers']
    end = layer if layer >= 0 else depth + 1 + layer
    size, patch = vision['image_size'], vision['patch_size']
    if not 0 <= end <= depth or size % patch or vision['hidden_size'] % vision['num_attention_heads']:
        raise ValueError('invalid CLIP feature layer or geometry')
    if activation not in ('gelu', 'silu') or vision.get('hidden_act', 'quick_gelu') not in ('gelu', 'quick_gelu'):
        raise ValueError('unsupported projector or vision activation')
    count = (size // patch) ** 2 + int(strategy == 'full')
    settings = dict(vision=vision, processor=processor, end=end, strategy=strategy, activation=activation)
    desc = dict(format='ember-clip-v1', slots=count * max_images, patches=count,
                width=width, max_images=max_images)
    return desc, settings


def save_vision(writer, desc, settings, tensors):
    from safetensors.torch import save_file
    from hashlib import file_digest
    sub = writer.root / 'vision'
    sub.mkdir()
    file = sub / 'clip.safetensors'
    save_file(tensors, file)
    with file.open('rb') as f:
        settings['checksum'] = file_digest(f, 'sha256').hexdigest()
    data = json.dumps(settings, sort_keys=True).encode()
    (sub / 'vision.json').write_bytes(data)
    desc['encoder'] = sha256(data).hexdigest()


def decoder_config(raw):
    # Some LLaVA exports store only differences from the Llama defaults.
    text = dict(raw['text_config'])
    text.setdefault('model_type', 'llama')
    if text['model_type'] == 'llama':
        text.setdefault('hidden_size', 4096)
        text.setdefault('intermediate_size', 11008)
        text.setdefault('num_hidden_layers', 32)
        text.setdefault('num_attention_heads', 32)
        text.setdefault('num_key_value_heads', text['num_attention_heads'])
        text.setdefault('rms_norm_eps', 1e-6)
        text.setdefault('vocab_size', raw.get('vocab_size', 32000))
    if text['model_type'] not in ('llama', 'qwen3') or text.get('quantization_config'):
        raise ValueError('expected a Llama or Qwen3 language backbone')
    return text


def prepare(model, output, max_images=1, *, bf16=False):
    root = Path(model)
    raw = json.loads((root / 'config.json').read_bytes())
    if raw['model_type'] != 'llava' or raw.get('quantization_config'):
        raise ValueError('expected a floating-point LLaVA checkpoint')
    text = decoder_config(raw)
    processor = json.loads((root / 'preprocessor_config.json').read_bytes())
    desc, settings = plan(raw['vision_config'], processor, text['hidden_size'],
                          layer=raw.get('vision_feature_layer', -2),
                          strategy=raw.get('vision_feature_select_strategy', 'default'),
                          activation=raw.get('projector_hidden_act', 'gelu'), max_images=max_images)
    writer = Writer(root, output)
    files = sources(root)
    visual = {}
    for key in sorted(files):
        name = key.removeprefix('model.')
        if name.startswith('vision_tower.'):
            short = name.removeprefix('vision_tower.').removeprefix('vision_model.')
            if short.startswith('encoder.layers.') and int(short.split('.')[2]) >= settings['end']:
                continue
            if short.startswith('post_layernorm.'):
                continue
            visual[short] = read(files, key)
        elif name.startswith('multi_modal_projector.'):
            visual[name.replace('multi_modal_projector.', 'projector.')] = read(files, key)
        elif name.startswith('language_model.') or name == 'lm_head.weight':
            tensor = name.removeprefix('language_model.')
            if not tensor.startswith('model.') and tensor != 'lm_head.weight':
                tensor = 'model.' + tensor
            weight = read(files, key)
            writer.add(tensor, weight.bfloat16() if bf16 else weight)
        else:
            raise ValueError(f'unsupported LLaVA parameter {key}')
    from ember.multimodal.encoder import check_encoder
    check_encoder(desc, settings, visual)
    save_vision(writer, desc, settings, visual)
    if bf16:
        text['torch_dtype'] = 'bfloat16'
        if 'dtype' in text:
            text['dtype'] = 'bfloat16'
    text['ember_vision'] = desc
    for key in ('eos_token_id', 'bos_token_id', 'pad_token_id'):
        if key in raw and raw[key] is not None:
            text.setdefault(key, raw[key])
    return writer.finish(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-images', type=int, default=1)
    parser.add_argument('--bf16', action='store_true', help='Prepare the decoder for native BF16 weight indexing')
    print(json.dumps(prepare(**vars(parser.parse_args()))))
