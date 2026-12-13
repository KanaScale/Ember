from types import SimpleNamespace
import json

import pytest

from ember.distributed.dp_engine import DataParallelEngine
from ember.weights.replica_gather import stripe_bytes


def test_tokenizer_resolution(tmp_path, monkeypatch):
    import sys
    from ember.distributed.dp_engine import _tokenizer_class
    module = SimpleNamespace(__version__='5.19.0', Qwen2Tokenizer=object(), AutoTokenizer=object())
    monkeypatch.setitem(sys.modules, 'transformers', module)
    path = tmp_path / 'tokenizer_config.json'
    assert _tokenizer_class(tmp_path) == module.AutoTokenizer
    path.write_text(json.dumps(dict(tokenizer_class='Qwen2Tokenizer')))
    assert _tokenizer_class(tmp_path) == module.Qwen2Tokenizer
    module.__version__ = '4'
    assert _tokenizer_class(tmp_path) == module.AutoTokenizer
    module.__version__ = '5.19.0'
    path.write_text(json.dumps(dict(tokenizer_class='Qwen2Tokenizer', auto_map={})))
    assert _tokenizer_class(tmp_path) == module.AutoTokenizer


def test_split_dense_byte_ranges():
    view = SimpleNamespace(width=10240, pitch=10240, rows=151936, padding=0)
    assert stripe_bytes(view, 4) * 4 == 151936 * 10240
    for key, value in [('pitch', 20480), ('padding', 2), ('rows', 0)]:
        with pytest.raises(ValueError):
            stripe_bytes(SimpleNamespace(**{**vars(view), key: value}), 4)
    with pytest.raises(ValueError):
        stripe_bytes(SimpleNamespace(width=2, pitch=2, rows=17, padding=0), 4)


def test_require_matching_indices(tmp_path, monkeypatch):
    dp = DataParallelEngine.__new__(DataParallelEngine)
    dp.dp_size, dp.archive = 4, tmp_path
    dp.config = SimpleNamespace(world_size=1, decode_fastpath=True)
    manifest = dict(replicas=[dict(archive=f'dp_{i}') for i in range(4)])
    group = dict(startup=dict(weight_index=True), weight_indices=['a'], layout=dict(ffn='local'))
    def publish(i):
        path = tmp_path / f'dp_{i}'
        path.mkdir(exist_ok=True)
        (path / 'complete.json').write_text(json.dumps(dict(execution_plan=dict(payload=dict(group=group)))))
    for i in range(4):
        publish(i)
    dp._validate_gather(manifest)
    dp.device_groups = tuple((d,) for d in '4567')
    monkeypatch.delenv('EMBER_DP_WEIGHT_GATHER', raising=False)
    monkeypatch.delenv('EMBER_WEIGHT_TRANSFER_LIBRARY', raising=False)
    assert not dp._select_gather(manifest)
    index = tmp_path / 'dp_0/rank_0/weight-index.json'
    index.parent.mkdir()
    def views(pad):
        index.write_text(json.dumps([1, [], {}, [['file', 0, 'weight', 0, 2, 8, 8, pad, None]]]))
    views(0)
    monkeypatch.setenv('EMBER_WEIGHT_TRANSFER_LIBRARY', 'native.so')
    monkeypatch.setattr('ember.weights.replica_gather.supports_nvlink',
                        lambda devices, lib: devices == list('4567') and lib == 'native.so')
    assert dp._select_gather(manifest)
    # New SAVE receipts carry the divisor. No need to parse the weight
    # descriptors again in the coordinator, even for a different DP width.
    pair = dict(replicas=manifest['replicas'][:2])
    for i in range(2):
        path = tmp_path / f'dp_{i}' / 'complete.json'
        record = json.loads(path.read_text())
        record['ranks'] = [dict(stages=dict(weight_index=dict(stripe_unit=2)))]
        path.write_text(json.dumps(record))
    dp.dp_size, dp.device_groups = 2, (('4',), ('5',))
    with monkeypatch.context() as m:
        m.setattr('ember.weights.replica_gather.supports_nvlink', lambda devices, lib: devices == list('45'))
        m.setattr('ember.weights.replica_gather.splittable_index', lambda *args: pytest.fail('index reread'))
        assert dp._select_gather(pair)
        assert 'NVLink' in dp._gather_reason
    dp.dp_size, dp.device_groups = 4, tuple((d,) for d in '4567')
    for i in range(2):
        publish(i)
    monkeypatch.setenv('EMBER_DP_WEIGHT_GATHER', '0')
    assert not dp._select_gather(manifest)
    monkeypatch.setenv('EMBER_DP_WEIGHT_GATHER', 'auto')
    views(4)
    assert not dp._select_gather(manifest)
    views(0)
    monkeypatch.setattr('ember.weights.replica_gather.supports_nvlink', lambda *args: False)
    assert not dp._select_gather(manifest)
    monkeypatch.setenv('EMBER_DP_WEIGHT_GATHER', '1')
    assert dp._select_gather(manifest)
    group['weight_indices'] = ['b']
    publish(3)
    with pytest.raises(ValueError, match='identical'):
        dp._select_gather(manifest)
    monkeypatch.delenv('EMBER_DP_WEIGHT_GATHER')
    assert not dp._select_gather(manifest)
    group['weight_indices'] = []
    publish(3)
    with pytest.raises(ValueError, match='indexed'):
        dp._validate_gather(manifest)
    dp.config.world_size = 4
    with pytest.raises(ValueError, match='TP1'):
        dp._validate_gather(manifest)
    assert not dp._select_gather(manifest)


def test_meta_has_no_random_embedding_or_rope_compute(monkeypatch):
    import torch
    from ember.models.dense_tp import build_tp_model
    from ember.models.qwen3 import Qwen3Config
    from ember.models.rope import rope_frequencies
    config = Qwen3Config(512, 128, 128, 2, 2, 2, 64, 1e-6, 1e6, False, False)
    collective = SimpleNamespace(world_size=1, rank=0)
    real = build_tp_model(config, collective, decode_fastpath=True)
    assert torch.equal(real.model.layers[0].self_attn.inv_freq, rope_frequencies(config))
    assert real.model.embed_tokens.weight.std() > 0

    def unexpected(*args, **kwargs):
        pytest.fail('meta model initialized values')

    monkeypatch.setattr(torch.nn.init, 'normal_', unexpected)
    monkeypatch.setattr('ember.models.dense.rope_frequencies', unexpected)
    with torch.device('meta'):
        meta = build_tp_model(config, collective, decode_fastpath=True)
    def shapes(model):
        return [(n, t.shape, t.dtype) for n, t in (*model.named_parameters(), *model.named_buffers())]
    assert shapes(real) == shapes(meta)
    assert all(t.is_meta for t in meta.buffers())
