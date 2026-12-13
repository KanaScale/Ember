"""A current batch shares common snapshots without hiding per-layer changes."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests import test_graph63_attention_packet as fixtures
from tests.test_graph63_attention_packet import Tensor
from ember.research.graph63_attention_packet import _current_tensors
from ember.bindings.owner_validation import owner_validation_batch
from experiments.current_attention_resources import prepare_attention_batch


class AttentionResourceBatchTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.CurrentAttentionPacketTests()
        fixture.setUp()
        self.f = fixture
        layers = []
        self.kvs = []
        for i in range(64):
            layer = copy.copy(fixture.layer)
            layer.layer_id = i
            layers.append(SimpleNamespace(self_attn=SimpleNamespace(attn=layer)))
            self.kvs.append(tuple(Tensor(0x1000000 + i*0x100000 + j*0x40000,
                'bfloat16', (100, 2, 128), (256, 128, 1)) for j in range(2)))
        fixture.lease.runner.model.model.layers = layers
        fixture.backend.kv_layers.read = lambda index: SimpleNamespace(kv=lambda: self.kvs[index])
        self.rows = [dict(layer_id=i, node_id=9+i*16, query_offset=100, output_offset=8192)
                     for i in range(64)]
        self.alibi = SimpleNamespace(lookup=lambda: fixture.alibi)

    def build(self):
        return prepare_attention_batch(self.f.held, self.f.arena, self.rows, self.alibi, 1)

    def test_matches_old_snapshot_and_retains_all_owners(self):
        calls = self.build()
        self.assertEqual(len({id(call.resources) for call in calls}), 1)
        for i, call in enumerate(calls):
            self.assertEqual(call.entry.kv + call.resources.common_tensors,
                _current_tensors(self.f.wrapper, self.kvs[i], self.f.alibi))
            self.assertIs(call.layer, self.f.lease.runner.model.model.layers[i].self_attn.attn)
        calls[0].require_live()

    def test_shared_workspace_replacement_is_rejected(self):
        calls = self.build()
        self.f.wrapper._int_workspace_buffer = Tensor(0xb00000, 'uint8', (8388608,), (1,))
        with self.assertRaisesRegex(ValueError, 'shared storage'):
            calls[17].require_live()

    def test_single_layer_kv_replacement_is_rejected(self):
        calls = self.build()
        self.kvs[61] = (Tensor(0xe00000, 'bfloat16', (100,2,128), (256,128,1)), self.kvs[61][1])
        with self.assertRaisesRegex(ValueError, 'KV storage'):
            calls[0].require_live()

    def test_plan_module_layer_and_expiry_are_rejected(self):
        for mutation in ('plan', 'module', 'layer', 'scalar', 'expiry'):
            with self.subTest(mutation=mutation):
                self.setUp()
                calls = self.build()
                if mutation == 'plan': self.f.wrapper._plan_info[5] += 16
                if mutation == 'module': self.f.wrapper._cached_module = object()
                if mutation == 'layer':
                    layers = self.f.lease.runner.model.model.layers
                    layers[2].self_attn.attn = copy.copy(layers[2].self_attn.attn)
                if mutation == 'scalar': self.f.lease.runner.model.model.layers[3].self_attn.attn.scaling *= 2
                if mutation == 'expiry': self.f.lease.live = False
                with self.assertRaises(ValueError): calls[0].require_live()

    def test_shared_checks_run_once_per_explicit_immutable_phase(self):
        import experiments.current_attention_resources as resources
        with patch.object(resources, '_common_tensors', wraps=resources._common_tensors) as shared:
            with owner_validation_batch():
                calls = self.build()
                for call in calls: call.require_live()
                self.assertEqual(shared.call_count, 2)  # snapshot plus validation
            calls[0].require_live()
            self.assertEqual(shared.call_count, 3)
        self.f.wrapper._plan_info[5] += 16
        with owner_validation_batch(), self.assertRaises(ValueError):
            calls[0].require_live()

    def test_wrong_source_or_scope_rejected(self):
        self.rows[-1]['layer_id'] = 0
        with self.assertRaises(ValueError): self.build()


if __name__ == '__main__':
    unittest.main()
