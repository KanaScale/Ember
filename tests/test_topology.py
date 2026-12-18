from unittest.mock import patch

import pytest

from ember.cli import main
from ember.distributed.config import ParallelConfig
from ember.distributed.layout import GroupLayout, RequestSlots
from ember.distributed.topology import ParallelTopology


@pytest.mark.parametrize('tp,ep,width', [(1, None, 1), (2, None, 2), (4, 4, 4), (1, 4, 4)])
def test_parallel_axes(tp, ep, width):
    topology = ParallelTopology(2, tp, ep)
    assert topology.total_gpus == 2 * width
    devices = tuple(map(str, reversed(range(2 * width))))
    assert topology.device_groups(devices) == (devices[:width], devices[width:])
    with pytest.raises(ValueError, match='distinct'):
        topology.device_groups(devices[:-1])
    with pytest.raises(ValueError, match='distinct'):
        topology.device_groups(devices, devices[:width] * 2)


def test_moe_defaults_to_colocated_experts():
    config = ParallelConfig('model', world_size=4)
    layout = GroupLayout.resolve(config, 'qwen3_moe')
    assert layout.attention_tp == layout.expert_parallel == layout.width == 4
    assert layout.kv == 'shared'
    assert GroupLayout.resolve(config, 'qwen3').expert_parallel == 1
    with pytest.raises(ValueError, match='must divide'):
        ParallelTopology(1, 4, 2)


@pytest.mark.parametrize('tp', [1, 2, 4])
def test_cli_dp_tp_ep(tp):
    with patch('ember.distributed.config.model_identity', return_value={'model_type': 'qwen3_moe'}), \
            patch('ember.distributed.dp_engine.DataParallelEngine') as factory:
        factory.return_value.generate.return_value = {}
        main(['--model', 'model', '--tp-size', str(tp), '--ep-size', '4',
              '--dp-size', '2', '--prompt', 'hello'])
        config, dp = factory.call_args.args
        topology = ParallelTopology.from_config(config, dp, 'qwen3_moe')
        assert topology == ParallelTopology(2, tp, 4)
        assert topology.total_gpus == 8


def test_slot_state_belongs_to_replica():
    config = ParallelConfig('model', world_size=4, attention_tp_size=1, ep_attention_dp=True)
    layout = GroupLayout.resolve(config, 'qwen3_moe')
    first, second = [RequestSlots(layout, 128, 16) for _ in range(2)]
    first.owners['same'] = 0
    second.owners['same'] = 1
    assert first.owners['same'] == 0
