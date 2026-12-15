from dataclasses import asdict, replace
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from ember.distributed.config import ParallelConfig, validate_archive
from ember.distributed.layout import GroupLayout, RequestSlots
from ember.execution.decode_buckets import DecodeBuckets, default_buckets
from ember.graphs.graph_manager import GraphManager
from ember.resources.workspace_plan import attention_policy, plan_attention, QWEN_LONG_SIGNATURE
from ember.scheduling.scheduler import StepPlan


SIZES = (1, 2, 4, 8, 16, 32, 36, 64)
POWERS = (1, 2, 4, 8, 16, 32, 64)
TEN = (1, 2, 4, 8, 16, 24, 32, 40, 48, 64)
STEP4 = (1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64)


def test_step4_uses_the_explicit_archive_and_lookup():
    cfg = ParallelConfig('model', max_batch=64, decode_buckets='step4', mode='save', archive='table')
    assert cfg.decode_plan.sizes == STEP4
    assert cfg.compatibility()['decode_buckets'] == list(STEP4)
    assert cfg.compatibility() == replace(cfg, mode='load', decode_buckets=list(STEP4)).compatibility()
    assert cfg.compatibility() != replace(cfg, decode_buckets=SIZES).compatibility()
    for n in range(1,65):
        assert cfg.decode_plan.lookup[n] == min(s for s in STEP4 if s >= n)
        assert 0 <= cfg.decode_plan.lookup[n] - n <= 3


def test_step4_scales_with_local_capacity():
    for n in (1,2,3,4,8):
        assert DecodeBuckets.resolve(n,'step4') == DecodeBuckets.resolve(n)
    assert DecodeBuckets.resolve(37,'step4').sizes == STEP4[:12] + (64,)
    cfg = ParallelConfig('model', world_size=4, attention_tp_size=1, ep_attention_dp=True,
                         max_batch=64, decode_buckets='step4')
    assert cfg.decode_plan.sizes == (1,2,4,8,12,16)
    assert replace(cfg, ep_attention_dp=False, attention_tp_size=0,
                   decode_buckets='step4').decode_plan.sizes == STEP4


def test_default_identity_and_lookup():
    original = ParallelConfig('model', max_batch=64)
    assert default_buckets(64) == original.decode_plan.sizes == TEN
    assert original.compatibility()['decode_buckets'] == list(TEN)
    assert replace(original, decode_buckets=default_buckets(64)).compatibility() == original.compatibility()
    assert all(original.decode_plan.lookup[n] == min(b for b in TEN if b >= n) for n in range(1,65))
    assert DecodeBuckets.resolve(5).sizes == (1,2,4,8)
    custom = replace(original, decode_buckets=list(SIZES))
    assert custom.compatibility() != original.compatibility()
    assert json.loads(json.dumps(custom.compatibility())) == custom.compatibility()
    assert custom.decode_plan.lookup[32:38] == (32,36,36,36,36,64)
    assert replace(custom, mode='load', archive='table').compatibility() == custom.compatibility()


@pytest.mark.parametrize('rows', [1, 16, 32, 48, 63, 65, 128])
def test_other_limits_keep_power_layout(rows):
    cfg = ParallelConfig('model', max_batch=rows)
    assert cfg.decode_plan == DecodeBuckets.powers(rows)
    assert 'decode_buckets' not in cfg.compatibility()


def test_owner_default_is_rank_local():
    cfg = ParallelConfig('model', world_size=4, attention_tp_size=1, ep_attention_dp=True, max_batch=64)
    assert cfg.decode_plan.sizes == (1,2,4,8,16)
    assert replace(cfg, max_batch=256).decode_plan.sizes == TEN


@pytest.mark.parametrize('sizes', [(), POWERS, SIZES, 'step4'])
def test_implicit_load_recovers_archive_layout(tmp_path, sizes):
    saved = ParallelConfig('model', mode='save', archive=str(tmp_path), max_batch=64, decode_buckets=sizes)
    identity = {'configuration': saved.compatibility()}
    assert ('decode_buckets' not in identity['configuration']) == (sizes == POWERS)
    manifest = dict(format='ember-tp-v2', identity=identity, ranks=[{'rank':i} for i in range(saved.world_size)])
    (tmp_path/'complete.json').write_text(json.dumps(manifest))
    loaded = replace(saved, mode='load', decode_buckets=())
    assert loaded.decode_plan == saved.decode_plan
    assert ParallelConfig(**asdict(loaded)).decode_plan == saved.decode_plan
    validate_archive(tmp_path, {'configuration': loaded.compatibility()})
    wrong = replace(loaded, decode_buckets=POWERS if saved.decode_plan.sizes==TEN else TEN)
    with pytest.raises(ValueError, match='configuration differs'):
        validate_archive(tmp_path, {'configuration': wrong.compatibility()})


@pytest.mark.parametrize('sizes', [(1,4), (1,2,2,4), (1,2,4,3), (1,2,4,5),
                                   (1,2,3.5,4), (0,1,2,4), (True,2,4)])
def test_invalid_layouts(sizes):
    with pytest.raises(ValueError, match='decode_buckets'):
        ParallelConfig('model', decode_buckets=sizes)


def test_plan_and_replay_choose_the_same_entry():
    execution = Mock(plan_seconds=0)
    execution._allocate.side_effect = lambda n: SimpleNamespace(batch=n, graph=Mock(), output=Mock())
    with patch('torch.cuda.Stream'), patch('torch.cuda.current_stream'):
        manager = GraphManager(None, Mock(), max_batch=64, max_context=4096, mode='native',
                               execution=execution, decode_plan=DecodeBuckets.resolve(64, SIZES))
        execution.prepare_resources.assert_called_once_with(SIZES)
        assert tuple(manager.entries) == SIZES
        for n, size in [(32,32), (33,36), (36,36), (37,64)]:
            plan = StepPlan((SimpleNamespace(sample=False),)*n)
            manager.prepare(plan)
            execution.prepare.assert_called_with(manager.entries[size], plan)
            manager.execute(plan, use_graph=True, sample=False)
        assert manager.graph_replay_buckets == {32:1,36:2,64:1}


@pytest.mark.parametrize('sizes', [(), POWERS, SIZES, 'step4'])
def test_shared_workspace_and_saved_profile(sizes):
    cfg = ParallelConfig('model', world_size=4, max_batch=64, max_context=4096,
                         decode_buckets=sizes, decode_fastpath=True)
    model = SimpleNamespace(num_attention_heads=16, num_key_value_heads=2, head_dim=128)
    with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=True):
        profile, workspace = plan_attention(cfg, model, capability=(9,0), torch_version='2.14.1+cu130')
        assert profile.name == 'shared-compact-tc'
        assert len(workspace.slots) == 1 and workspace.storage_bytes == 128*2**20
        assert {r.id for r in workspace.resources} == {'prefill.float'} | {
            f'decode.{n}.float' for n in cfg.decode_plan.sizes}
    with patch('ember.resources.workspace_plan.qualified_backend_files', return_value=False):
        with pytest.raises(ValueError, match='differs from SAVE'):
            attention_policy(cfg.decode_plan.sizes, QWEN_LONG_SIGNATURE, profile.name)


def test_owner_rows_keep_symmetric_local_buckets():
    cfg = ParallelConfig('model', world_size=4, attention_tp_size=1, ep_attention_dp=True,
                         max_batch=16, decode_buckets=[1,2,3,4])
    slots = RequestSlots(GroupLayout.resolve(cfg, 'qwen3_moe'), 128, 16, cfg.decode_plan)
    plan = StepPlan(tuple(SimpleNamespace(request_id=str(i)) for i in range(9)))
    parts = list(slots.split_decode(plan))
    assert [len(p.tasks) for p in parts] == [3]*4
    assert parts[0].tasks[2] is plan.tasks[8]
