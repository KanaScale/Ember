from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ember.execution.flashinfer_aot import _inventory, stage_libraries, verify_libraries
from ember.execution.moe_aot import _bind_routing_module
from ember.execution.startup import StartupArtifacts


def test_legacy_startup_and_ep_contract(monkeypatch):
    monkeypatch.delenv('EMBER_EP_EAGER_PREFILL', raising=False)
    config = SimpleNamespace(uses_init_plan=True, ep_prefill=True, prefill_chunk_size=128,
                             world_size=4, ep_attention_dp=True, attention='flashinfer',
                             fa3_fence=False, prefill_graphs=False)
    legacy = StartupArtifacts(False, False, False, True, False)
    assert not legacy.ep_prefill_aot
    active = StartupArtifacts(False, False, False, True, False, ep_prefill_aot=True)
    active.validate(config)
    config.ep_attention_dp = False
    legacy.validate(config)
    with pytest.raises(ValueError, match='EP prefill AOT'):
        active.validate(config)


def test_routing_uses_original_cache():
    utils = SimpleNamespace(gen_moe_utils_module=object())
    original = utils.gen_moe_utils_module
    get = lru_cache()(lambda: utils.gen_moe_utils_module().build_and_load())
    utils._get_moe_utils_module = get
    binary = object()
    _bind_routing_module(utils, binary)
    assert utils.gen_moe_utils_module is original
    assert get() is binary and get.cache_info().hits == 1
    with pytest.raises(RuntimeError, match='already initialized'):
        _bind_routing_module(utils, object())


def test_routing_restores_factory_on_failure():
    original = object()
    utils = SimpleNamespace(gen_moe_utils_module=original, _get_moe_utils_module=lru_cache()(lambda: object()))
    with pytest.raises(RuntimeError, match='failed to bind'):
        _bind_routing_module(utils, object())
    assert utils.gen_moe_utils_module is original


def test_ep_operator_inventory(tmp_path):
    source = tmp_path / '90a' / 'jit'
    binary = source / 'moe_utils' / 'moe_utils.so'
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b'compiled')
    env = SimpleNamespace(FLASHINFER_JIT_DIR=source)
    with patch.dict('sys.modules', {'flashinfer.jit': SimpleNamespace(env=env)}), \
            patch('importlib.metadata.version', return_value='0.7.4'), \
            patch('ember.execution.flashinfer_aot._mapped', return_value={'moe_utils': binary}) as mapped:
        saved = stage_libraries(tmp_path, saving=True, operator='moe_utils')
        assert stage_libraries(tmp_path, saving=False, operator='moe_utils') == saved
        verify_libraries(saved, operator='moe_utils')
        mapped.return_value = {}
        with pytest.raises(RuntimeError, match='failed to bind'):
            verify_libraries(saved, operator='moe_utils')
        (env.FLASHINFER_AOT_DIR / 'moe_utils' / binary.name).write_bytes(b'changed')
        with pytest.raises(ValueError, match='incompatible'):
            stage_libraries(tmp_path, saving=False, operator='moe_utils')
        (binary.parent / 'extra.so').touch()
        with pytest.raises(ValueError, match='layout'):
            _inventory(source)


def test_ep_save_defaults_to_verified_backend(monkeypatch):
    from dataclasses import replace
    from ember.execution.planning import GroupPlan
    from tests.test_execution_manifest import ep

    config, _ = ep()
    config = replace(config, mode='save', archive='/a', attention='flashinfer')
    model = dict(model_type='qwen3_moe', head_dim=128)
    monkeypatch.delenv('EMBER_EP_PREFILL_AOT', raising=False)
    monkeypatch.setenv('EMBER_MOE_AOT', '1')
    monkeypatch.setenv('EMBER_EP_EXECUTION_FUSION', '1')
    with patch('importlib.metadata.version', return_value='0.7.4'):
        assert GroupPlan.resolve(config, 'qwen3_moe', model=model).startup.ep_prefill_aot
        assert not StartupArtifacts.resolve(config, model=dict(model, head_dim=64)).ep_prefill_aot
        assert not StartupArtifacts.resolve(replace(config, mode='load'), model=model).ep_prefill_aot
    with patch('importlib.metadata.version', return_value='0.8.0'):
        assert not StartupArtifacts.resolve(config, model=model).ep_prefill_aot
    monkeypatch.setenv('EMBER_EP_PREFILL_AOT', '0')
    with patch('importlib.metadata.version', return_value='0.7.4'):
        assert not StartupArtifacts.resolve(config, model=model).ep_prefill_aot


def test_only_save_selects_new_artifacts(monkeypatch):
    monkeypatch.setenv('EMBER_EP_PREFILL_AOT', '1')
    config = SimpleNamespace(uses_init_plan=True, decode_fusion=False, prefill_graphs=False, mode='save')
    assert StartupArtifacts.resolve(config).ep_prefill_aot
    config.mode = 'load'
    assert not StartupArtifacts.resolve(config).ep_prefill_aot
