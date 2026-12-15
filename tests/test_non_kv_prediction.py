import json

import pytest

from experiments.non_kv_prediction import account, predict


def rank(i, used):
    groups = [dict(memory='device',owner='model',storage_bytes=60),
              dict(memory='device',owner='kv-cache',storage_bytes=16),
              dict(memory='host_pinned',owner='input',storage_bytes=256)]
    return dict(rank=i,capture_calls=1,kv_residency=dict(group_bytes=16,virtual_bytes=128),
                budget_snapshot=dict(device_used_bytes=used,kv_resident_bytes=16,total_bytes=256),
                resource_memory=dict(execution=dict(groups=groups),attention_workspace_planned_bytes=4,
                                     declared_device_bytes=80,torch_reserved_bytes=80))


INIT = dict(events=[dict(type='alloc',size=12)])
GRAPH = dict(allocator_events=dict(events=[dict(type='alloc',size=8)]),nodes=[{},{}])


def test_replayed_storage_is_counted_once():
    row = account(rank(0,116),INIT,[GRAPH],3)
    assert row['declared_non_kv_bytes']==64
    assert row['estimated_torch_reserved_bytes']==60
    assert row['outside_reserve_bytes']==20
    assert row['predicted_non_kv_bytes']==106
    with pytest.raises(ValueError,match='incomplete'):
        account(rank(0,116),INIT,[],3)
    with pytest.raises(ValueError,match='append-only'):
        account(rank(0,116),dict(events=[dict(type='free')]),[GRAPH],3)


def test_worst_rank_boundary_and_virtual_cap(tmp_path):
    ranks = [rank(0,116),rank(1,132)]
    (tmp_path/'complete.json').write_text(json.dumps(dict(ranks=ranks)))
    for r in ranks:
        folder = tmp_path/f"rank_{r['rank']}"
        folder.mkdir()
        meta = dict(execution_resources=dict(contracts=dict(graph_memory=dict(allocation='shared-capture-pool'))),
                    restore_init_plan=dict(memory=dict(events=INIT)))
        (folder/'ember.json').write_text(json.dumps(meta))
        (folder/'graph_0_decode_1.json').write_text(json.dumps(GRAPH))
    result = predict(tmp_path,154,bytes_per_node=3)
    assert result['binding']['rank_non_kv_bytes']==[106,122]
    assert result['binding']['kv_group_limit']==2 and result['headroom_bytes']==0
    assert predict(tmp_path,153,bytes_per_node=3)['binding']['kv_group_limit']==1
    assert predict(tmp_path,300,bytes_per_node=3)['binding']['kv_group_limit']==8
    with pytest.raises(ValueError,match='pinned KV'):
        predict(tmp_path,137,bytes_per_node=3)
