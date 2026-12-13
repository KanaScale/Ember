"""CPU invariants for selection across equivalent local layouts."""
from dataclasses import asdict, replace
from unittest.mock import patch

import pytest

from ember.distributed.collective import Collective
from ember.execution.startup import StartupArtifacts, StartupPlan
from ember.execution.policy import schedule_report
from ember.resources.workspace_plan import attention_policy, QWEN_TP2_SIGNATURE
from ember.weights.replica_gather import stripe_unit
from tests.test_mixed_prefill_budget import config


@pytest.mark.parametrize('width', [1, 2, 4])
def test_local_policy_crosses_sharding_boundaries(width, monkeypatch):
    for key in ('NONFUSED_INIT_PLAN', 'EARLY_MODEL_META', 'WEIGHT_TRANSFER_OVERLAP',
                'TP_EARLY_BACKEND', 'TP_PRIME', 'STARTUP_OVERLAP'):
        monkeypatch.setenv('EMBER_' + key, '1')
    c = replace(config(), world_size=width, prefill_qkv_fusion=True,
                overlap_weight_loading=True, prefill_token_relay=True,
                mixed_forward=True, batch_token_budget=512)
    assert 'capabilities' not in asdict(c)
    assert schedule_report(c)['pack']['enabled']
    assert not schedule_report(c)['kv_leaf_candidates']['enabled']
    assert not schedule_report(replace(c, optimize_turnover=False))['pack']['enabled']
    a = StartupArtifacts(True, True, True, False, False)
    startup = StartupPlan.bind(c, a, early_cuda=True)
    assert startup.early_backend and startup.prime_prefill
    monkeypatch.delenv('EMBER_TP_EARLY_BACKEND')
    monkeypatch.setenv('EMBER_WEIGHT_ON_STORAGE', '1')
    plan = StartupPlan.bind(c, a, early_cuda=True)
    assert plan.early_backend == (width > 1)
    assert plan.prime_prefill
    with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=True):
        signature = (width, *QWEN_TP2_SIGNATURE[1:])
        buckets = (1, 2, 4, 8, 16, 32, 64)
        assert attention_policy(buckets, signature).name == 'dedicated-tc'
        assert attention_policy(buckets, signature, 'dedicated').name == 'dedicated'


def test_transfer_plan_requires_whole_matching_stripes():
    def view(n, pitch=8, padding=0, gate=None):
        return ['file', 0, 'name', 0, n, 8, pitch, padding, gate]
    assert stripe_unit([view(2), view(3)]) == 4
    for other in (view(2, 16), view(2, padding=4), view(2, gate=['gate', 0])):
        assert stripe_unit([view(2), other]) == 0
    assert stripe_unit([]) == 0


def test_small_message_routes_require_compatible_transport():
    assert Collective(None, 8, topology=(0, 1), fastpath=True).small == 'local'
    assert Collective(None, 8, topology=(0, 2), fastpath=True).small == 'one_shot'
    c = Collective(None, 8, topology=(0, 4), ep_one_shot=True)
    assert c.small == 'multimem_one_shot' and c.routes()['small_limit_bytes'] == 65536
    with pytest.raises(ValueError, match='topology'):
        Collective(None, 8, topology=(0, 2), algorithm='multimem')
    with pytest.raises(ValueError, match='multicast'):
        Collective(None, 8, topology=(0, 2), ep_one_shot=True)
