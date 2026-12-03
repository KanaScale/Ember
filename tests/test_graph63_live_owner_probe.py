"""Host-only gate for the costly four-rank startup diagnostic."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments import graph63_live_owner_probe as probe


class LiveOwnerProbeTests(unittest.TestCase):
    def test_reaches_all_64_current_packet_calls_and_reports_capture_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('layout', 'offsets', 'library'):
                (root / name).write_bytes(name.encode())
            runner = SimpleNamespace(
                graph63_static_decode_runner=object(),
                graph63_static_prep_phase='static-prepared',
                graph63_decode_capture_calls=0,
                model=SimpleNamespace(model=SimpleNamespace(layers=[
                    SimpleNamespace(self_attn=SimpleNamespace(attn=object()))
                    for _ in range(64)])),
            )
            held = SimpleNamespace(probe={
                'graph_ready': False, 'first_plan_count': 1,
                'fast_replan_count': 1}, close=lambda: None)
            runner.prepare_graph63_first_plan = lambda **kwargs: held
            fake_torch = SimpleNamespace(cuda=SimpleNamespace(current_device=lambda: 0))
            ops = SimpleNamespace(get_current_alloc_offset=lambda: 100)
            fake_foundry = SimpleNamespace(ops=ops)
            order = []
            original_plan = runner.prepare_graph63_first_plan
            runner.prepare_graph63_first_plan = lambda **kwargs: (
                order.append('plan'), original_plan(**kwargs))[1]
            rows = [SimpleNamespace(layer_id=i) for i in range(64)]
            packet = SimpleNamespace(blob=bytes(384), require_live=lambda: None)
            env = {'EMBER_GRAPH63_LIVE_OWNER_PROBE': '1',
                   'EMBER_GRAPH63_PROBE_DIR': str(root),
                   'EMBER_GRAPH63_SHARED_LAYOUT': str(root / 'layout'),
                   'EMBER_GRAPH63_ATTENTION_OFFSETS': str(root / 'offsets'),
                   'EMBER_GRAPH63_PACKET_LIBRARY': str(root / 'library')}
            with (patch.dict(os.environ, env),
                  patch.dict(sys.modules, {'torch': fake_torch,
                                           'foundry': fake_foundry}),
                  patch.object(probe, '_begin_current_layout',
                               side_effect=lambda *_: (order.append('layout'),
                                   (SimpleNamespace(layout_started=True), 50, 100))[1]),
                  patch.object(probe, 'prepare_graph63_alibi', return_value=SimpleNamespace(lookup=lambda: None)),
                  patch.object(probe, 'materialize_graph63_activations',
                               side_effect=lambda *args, **kwargs: (order.append('arena'), object())[1]),
                  patch.object(probe, 'load_graph63_attention_offsets', return_value=rows),
                  patch.object(probe, 'Graph63PacketLibrary', return_value=lambda x: bytes(384)),
                  patch.object(probe, 'build_graph63_attention_packet', return_value=packet) as build):
                probe.run(runner, SimpleNamespace(tp_size=4, tp_rank=0))
            result = json.loads((root / 'rank-0.json').read_text())
            self.assertEqual(result['status'], 'prepared-current-parameters')
            self.assertEqual(result['capture_calls_after'], 0)
            self.assertEqual(result['packets'], 64)
            self.assertEqual(build.call_count, 64)
            self.assertEqual(order, ['layout', 'arena', 'plan'])


if __name__ == '__main__':
    unittest.main()
