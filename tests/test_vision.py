"""Pixel-to-logit checks with an independent CLIP oracle. No downloads."""
import json
from io import BytesIO
import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image
from safetensors.torch import save_file, load_file
import torch
from torch import nn

from ember.distributed.engine import DistributedEngine
from ember.models.qwen3_tp import load_qwen3_tp
from ember.models.visual_tokens import stage
from ember.vision import encode_pixels, expand, load_encoder, preprocess, ImageSession
from ember.weights.vision import prepare
from tests.test_weight_only import model_dir
from tests.test_lora import logits


def picture(color):
    data = BytesIO()
    Image.new('RGB', (12, 8), color).save(data, 'PNG')
    return data.getvalue()


def fixture(root):
    from transformers import CLIPVisionModel, CLIPVisionConfig
    from ember.models.qwen3 import Qwen3Config
    torch.manual_seed(19)
    lang = model_dir(root/'text', Qwen3Config(64, 32, 64, 1, 4, 2, 8, 1e-6, 10000., False, False))
    config = json.loads((lang/'config.json').read_bytes())
    raw = root/'llava'
    raw.mkdir()
    c = CLIPVisionConfig(image_size=8, patch_size=4, hidden_size=16, num_hidden_layers=2,
                         intermediate_size=32, num_attention_heads=4, hidden_act='quick_gelu')
    vision = CLIPVisionModel(c).eval()
    projector = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 32))
    weights = {'model.vision_tower.' + k: v for k, v in vision.state_dict().items()}
    for i, layer in enumerate((projector[0], projector[2]), 1):
        weights.update({f'model.multi_modal_projector.linear_{i}.' + k:v for k, v in layer.state_dict().items()})
    for key, val in load_file(lang/'model.safetensors').items():
        weights[key if key.startswith('lm_head.') else 'model.language_model.' + key[6:]] = val
    save_file(weights, raw/'model.safetensors')
    (raw/'config.json').write_text(json.dumps(dict(model_type='llava', text_config=config,
        vision_config=c.to_dict(), vision_feature_layer=-2)))
    (raw/'preprocessor_config.json').write_text(json.dumps(dict(size={'shortest_edge':8})))
    out = root/'converted'
    prepare(raw, out, max_images=2)
    return vision, projector, out


def test_clip_projection_and_rows(tmp_path):
    oracle, proj, root = fixture(tmp_path)
    desc = json.loads((root/'config.json').read_bytes())['ember_vision']
    settings, w = load_encoder(root, desc)
    images = [picture('red'), picture('blue')]
    pixels = torch.stack([preprocess(x, settings['processor'], 8) for x in images])
    with torch.inference_mode():
        actual = encode_pixels(pixels, settings, w)
        reference = proj(oracle(pixels, output_hidden_states=True).hidden_states[-2][:,1:])
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-5)
    tok = SimpleNamespace(encode=lambda part, add_special_tokens: ([1] if add_special_tokens else []) +
                          ([2] if part else []))
    seq = expand(tok, 'look<image>and<image>', 2, 64, desc)
    assert seq == [1, 2, 64,65,66,67, 2, 68,69,70,71]
    with pytest.raises(ValueError):
        expand(tok, '<image>', 2, 64, desc)
    model = load_qwen3_tp(root, SimpleNamespace(rank=0, world_size=1), device='cpu', dtype=torch.float32)
    before = logits(model)
    addr = model.model.embed_tokens.visual.data_ptr()
    assert stage(model, actual.numpy().tobytes()) == 8
    torch.testing.assert_close(model.model.embed_tokens(torch.tensor(seq))[[2,3,4,5,7,8,9,10]],
                               reference.flatten(0,1))
    from ember.cache.kv_cache import PagedKVStore, CacheGeometry
    def result():
        cache = PagedKVStore(CacheGeometry(1,4,4,2,8), device='cpu', dtype=torch.float32)
        return model.prefill_chunk(torch.tensor(seq[:7]), torch.arange(4,11),
                                   torch.tensor([], dtype=torch.long), cache, sample=True)
    a = result()
    stage(model, actual[:1].numpy().tobytes(), offset=4)
    assert torch.equal(result(), a)
    assert torch.equal(model.model.embed_tokens.visual[:4], model.model.embed_tokens.visual[4:])
    with pytest.raises(ValueError):
        stage(model, actual.numpy().tobytes(), offset=1)
    stage(model, actual.flip(0).numpy().tobytes())
    assert (result()-a).abs().max() > .01
    assert addr == model.model.embed_tokens.visual.data_ptr()
    assert torch.equal(logits(model), before)
    session = ImageSession(str(root), desc)
    try:
        buf = session.encode(images)
        torch.testing.assert_close(torch.frombuffer(bytearray(buf), dtype=torch.float32).reshape_as(actual),
                                   actual, atol=2e-6, rtol=1e-5)
    finally:
        session.close()


def test_image_admission_is_ordered_and_invalidates_prefix():
    e = DistributedEngine.__new__(DistributedEngine)
    e._vision = dict(width=8, max_images=2, patches=4)
    e.identity = {'model': {'vocab_size':64}}
    e.config = SimpleNamespace(max_context=16)
    e.stop_tokens = SimpleNamespace(resolve=lambda eid: eid)
    e.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [1] if text else [], eos_token_id=2)
    e._lock = threading.Lock()
    e._queue = queue.Queue()
    e._closing = e._failure = e.profile = False
    e._sinks, e._futures = {}, {}
    e.scheduler = SimpleNamespace(has_work=True, prefix=Mock(), submit=Mock())
    e._encoder = SimpleNamespace(encode=lambda images: bytes(128))
    e._rpc = Mock(return_value=[dict(rows=4)])
    with pytest.raises(ValueError, match='marker'):
        e.submit_images('x', [b'x'], 1)
    active = []
    for i in range(2):
        active.append(e.submit_images('x<image>', [b'x'], 1))
        e._admit(e._queue.get())
        assert active[-1].running()
        assert e._rpc.call_args.kwargs['offset'] == 4*i
        assert e.scheduler.submit.call_args.args[0].prompt_tokens == (1, *range(64+4*i, 68+4*i))
    with pytest.raises(BlockingIOError, match='slots'):
        e.submit_images('x<image>', [b'z'], 1)
    active[0].set_result(None)
    cancelled = e.submit_images('x<image>', [b'z'], 1)
    assert cancelled.cancel()
    e._admit(e._queue.get())
    e._encoder.encode = Mock(side_effect=ValueError('bad bytes'))
    with pytest.raises(ValueError, match='bad bytes'):
        e.submit_images('x<image>', [b'z'], 1)
    e._encoder.encode = lambda images: bytes(128)
    accepted = e.submit_images('x<image>', [b'y'], 1)
    e._admit(e._queue.get())
    assert accepted.running() and active[1].running()
    assert e.scheduler.submit.call_args.args[0].prompt_tokens == (1,64,65,66,67)
    assert e.scheduler.prefix.clear.call_count == 3
    with pytest.raises(ValueError, match='reserved'):
        e.submit_token_ids([[64]], 1)


def test_prepare_bf16_and_encoder_threads(tmp_path, monkeypatch):
    fixture(tmp_path)
    dst = tmp_path/'native'
    prepare(tmp_path/'llava', dst, max_images=4, bf16=True)
    cfg = json.loads((dst/'config.json').read_bytes())
    assert cfg['torch_dtype']=='bfloat16'
    assert cfg['ember_vision']['max_images']==4
    weights = load_file(next(dst.glob('*.safetensors')))
    assert all(w.dtype==torch.bfloat16 for w in weights.values())
    monkeypatch.setenv('EMBER_VISION_THREADS', '0')
    with pytest.raises(ValueError, match='positive'):
        ImageSession(str(dst), cfg['ember_vision'])


def test_diff_only_llava_config():
    from ember.models.llama import LlamaConfig
    from ember.weights.vision import decoder_config
    raw = dict(text_config=dict(model_type='llama', vocab_size=32064, rms_norm_eps=1e-5))
    c = LlamaConfig.from_dict(decoder_config(raw))
    assert (c.num_hidden_layers, c.hidden_size, c.head_dim, c.num_key_value_heads) == (32, 4096, 128, 32)
    assert c.vocab_size == 32064 and not c.qk_norm
