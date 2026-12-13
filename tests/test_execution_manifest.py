from dataclasses import replace
import json
from unittest.mock import patch

import pytest

from ember.distributed.config import ParallelConfig, commit_archive, validate_archive
from ember.execution.planning import GroupPlan, agreed_attention
from ember.resources.workspace_plan import attention_policy, QWEN_REPLICA_SIGNATURE


def ep():
    config = ParallelConfig('model', world_size=4, attention_tp_size=1, max_batch=16,
        max_context=4096, ep_attention_dp=True, ep_fused_moe=True, ep_one_shot=True,
        coalesce_prefill=True, coalesce_requests=16, batch_token_budget=32768,
        ep_decode_relay=True, ep_prefill_dp=True)
    return config, dict(configuration=config.compatibility(), model=dict(model_type='qwen3_moe'))


def test_plan_roundtrip_does_not_replan_or_freeze_scheduler(tmp_path, monkeypatch):
    config, identity = ep()
    monkeypatch.setenv('EMBER_EP_VOCAB_SHARD', '1')
    monkeypatch.setenv('EMBER_EP_INPUT_STAGING', '1')
    plan = GroupPlan.resolve(config, identity['model']['model_type'])
    assert plan.communication.rows == 32768 and plan.communication.gather_rows == 16
    assert plan.communication.algorithm == 'multimem' and plan.communication.ep_one_shot
    ranks = [dict(rank=i, attention_profile='dedicated') for i in range(4)]
    for rank in ranks:
        path = tmp_path / f"rank_{rank['rank']}"
        path.mkdir()
        (path / 'ember.json').write_text('{}')
    commit_archive(tmp_path, identity, ranks, plan.archive(identity, agreed_attention(ranks)))
    runtime = replace(config, ep_decode_relay=False, ep_prefill_dp=False, optimize_turnover=False)
    assert runtime.compatibility() == identity['configuration']
    record = validate_archive(tmp_path, identity)
    monkeypatch.delenv('EMBER_EP_VOCAB_SHARD')
    monkeypatch.delenv('EMBER_EP_INPUT_STAGING')
    monkeypatch.setenv('EMBER_EP_PLAN_REUSE', '0')
    with patch.object(GroupPlan, 'resolve', side_effect=AssertionError):
        restored, profile = GroupPlan.restore(runtime, identity, record)
    assert restored == plan and profile == 'dedicated' and restored.experts.vocab_shard
    assert restored.input_staging
    monkeypatch.setenv('EMBER_EP_INPUT_STAGING', '0')
    with pytest.raises(ValueError, match='operator selection'):
        GroupPlan.restore(config, identity, record)
    monkeypatch.delenv('EMBER_EP_INPUT_STAGING')
    monkeypatch.setenv('EMBER_EP_VOCAB_SHARD', '0')
    with pytest.raises(ValueError, match='operator selection'):
        GroupPlan.restore(config, identity, record)


def test_legacy_archive_and_damaged_new_plan():
    config, identity = ep()
    plan = GroupPlan.resolve(config, identity['model']['model_type'])
    record = dict(ranks=[dict(rank=i) for i in range(4)])
    assert GroupPlan.restore(config, identity, record) == (plan, None)
    for rank in record['ranks']:
        rank['attention_profile'] = 'dedicated'
    with pytest.raises(ValueError, match='checksum'):
        GroupPlan.restore(config, identity, record)
    record['execution_plan'] = plan.archive(identity, 'dedicated')
    record['ranks'][0]['attention_profile'] = 'dedicated-tc'
    with pytest.raises(ValueError, match='agree'):
        GroupPlan.restore(config, identity, record)
    record['execution_plan']['payload']['group']['communication']['rows'] = 1
    with pytest.raises(ValueError, match='checksum'):
        GroupPlan.restore(config, identity, record)


def test_backend_profile_requires_qualified_files_on_load():
    args = (1, 2, 4), QWEN_REPLICA_SIGNATURE
    with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=True):
        profile = attention_policy(*args)
        assert profile.tensor_core and not profile.shared_float
    with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=False):
        with pytest.raises(ValueError, match='differs from SAVE'):
            attention_policy(*args, profile.name)


@pytest.mark.parametrize('width,algorithm', [(1, 'local'), (2, 'two_shot'), (4, 'multimem')])
def test_tp_collective_geometry(width, algorithm):
    config = ParallelConfig('model', world_size=width, max_batch=5, decode_fastpath=True)
    plan = GroupPlan.resolve(config, 'qwen3')
    comm = plan.communication
    assert plan.input_staging
    assert comm.algorithm == algorithm and comm.gather_elements == 8 * width * 4
    assert comm.prefill_borrow_reduce_output == (width == 4)
    assert json.loads(json.dumps(plan.archive({}, 'dedicated'))) == plan.archive({}, 'dedicated')
