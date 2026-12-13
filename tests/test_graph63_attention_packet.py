"""Current-rank attention packet preparation without a model capture."""

import ctypes
from pathlib import Path
from types import SimpleNamespace
import unittest

from ember.bindings.binding_identity import BindingScope
from ember.research.graph63_activation_layout import (
    REGION_BASE, REGION_BYTES, START_OFFSET, Graph63ActivationArena,
)
from ember.research.graph63_attention_packet import (
    ACTIVATION_VIEWS_SHA256, Graph63AttentionOffsets, Graph63FlashinferInput,
    build_graph63_attention_packet, load_graph63_attention_offsets,
)
from ember.research.graph63_first_plan_owner import ProbedGraph63FirstPlan


class Storage:
    def __init__(self, address, nbytes):
        self._cdata = address + 1
        self._nbytes = nbytes

    def nbytes(self):
        return self._nbytes

    def data_ptr(self):
        return self._cdata - 1


class Tensor:
    def __init__(self, address, dtype, shape, stride):
        self._address = address
        self.dtype = 'torch.' + dtype
        self.shape = shape
        self._stride = stride
        width = {'bfloat16': 2, 'int32': 4, 'uint8': 1, 'float32': 4}[dtype]
        self._storage = Storage(address, shape[0] * stride[0] * width)
        self.device = 'cuda:0'

    def data_ptr(self):
        return self._address

    def stride(self):
        return self._stride

    def untyped_storage(self):
        return self._storage


class Lease:
    region_base = REGION_BASE
    region_nbytes = REGION_BYTES

    def __init__(self, scope):
        self.scope = scope
        self.epoch = 1
        self.live = True

    def require_live(self, scope):
        self.scope.require_same(scope)
        if not self.live:
            raise ValueError('expired activation owner')

    def require_current(self, scope, epoch):
        self.require_live(scope)
        if epoch != self.epoch:
            raise ValueError('expired plan owner')


class CurrentAttentionPacketTests(unittest.TestCase):
    def setUp(self):
        self.scope = BindingScope(0, 4, 'tp4', 'g1', 0, 'ctx', 'qwen3-graph63')
        self.lease = Lease(self.scope)
        self.arena = Graph63ActivationArena(
            self.scope, self.lease, ((START_OFFSET, 16384),))
        self.kv = (Tensor(0x100000, 'bfloat16', (100, 2, 128), (256, 128, 1)),
                   Tensor(0x200000, 'bfloat16', (100, 2, 128), (256, 128, 1)))
        self.alibi = Tensor(0x900000, 'float32', (16,), (1,))
        module = SimpleNamespace(paged_run=lambda *args: None)
        self.wrapper = SimpleNamespace(
            _cached_module=module, _backend='fa2', use_tensor_cores=True,
            _kv_layout='NHD', _window_left=-1, _rope_scale=None,
            _rope_theta=None,
            _plan_info=[78, 1, 976, 16, 0, 320, 640, 992, 960, 968,
                        0, 1277952, 1008, 1, 1],
            _qo_indptr_buf=Tensor(0x300000, 'int32', (2,), (1,)),
            _paged_kv_indptr_buf=Tensor(0x400000, 'int32', (2,), (1,)),
            _paged_kv_indices_buf=Tensor(0x500000, 'int32', (16384,), (1,)),
            _paged_kv_last_page_len_buf=Tensor(0x600000, 'int32', (1,), (1,)),
            _int_workspace_buffer=Tensor(0x700000, 'uint8', (8388608,), (1,)),
            _float_workspace_buffer=Tensor(0x800000, 'uint8', (536870912,), (1,)),
        )
        self.backend = SimpleNamespace(
            decode_cuda_graph_metadata={1: [self.wrapper]}, num_wrappers=1,
            kv_layers=SimpleNamespace(read=lambda layer: SimpleNamespace(
                kv=lambda: self.kv)))
        self.held = ProbedGraph63FirstPlan(
            SimpleNamespace(close=lambda: None), self.lease, {},
            {'kind': 'graph63-first-plan-probe', 'graph_ready': False,
             'rank_scope': self.scope, 'owner_epoch': 1,
             'completion_event': SimpleNamespace(query=lambda: True)})
        self.lease.decode_owner = SimpleNamespace(attn_backend=self.backend)
        self.layer = SimpleNamespace(layer_id=0, tp_q_head_num=16,
                                     head_dim=128, k_scale_float=None,
                                     v_scale_float=None, scaling=1 / 128**0.5,
                                     logit_cap=0)
        model_layer = SimpleNamespace(self_attn=SimpleNamespace(attn=self.layer))
        self.lease.runner = SimpleNamespace(model=SimpleNamespace(
            model=SimpleNamespace(layers=[model_layer])))
        self.seen = []

    def pack(self, input_value):
        self.seen.append((input_value.q, input_value.o, input_value.k,
                          input_value.plan[14], input_value.optional[2]))
        return bytes(384)

    def build(self):
        return build_graph63_attention_packet(
            held=self.held, arena=self.arena, layer=self.layer,
            offsets=Graph63AttentionOffsets(0, 9, 10, START_OFFSET,
                                            START_OFFSET + 4096,
                                            ACTIVATION_VIEWS_SHA256),
            alibi_lookup=lambda: self.alibi, packer=self.pack)

    def test_qualified_common_offsets_cover_all_layers(self):
        path = (Path(__file__).resolve().parents[1] / 'experiments/results/'
                'h20-2026-11-30-graph63-norm-forward/activation-views.json')
        rows = load_graph63_attention_offsets(path.read_bytes())
        self.assertEqual(len(rows), 64)
        self.assertEqual(rows[0].node_id, 9)
        with self.assertRaisesRegex(ValueError, 'unqualified'):
            load_graph63_attention_offsets(path.read_bytes() + b' ')

    def test_current_values_and_owner_recheck(self):
        self.assertEqual(ctypes.sizeof(Graph63FlashinferInput), 432)
        packet = self.build()
        self.assertEqual(self.seen, [(REGION_BASE + START_OFFSET,
                                      REGION_BASE + START_OFFSET + 4096,
                                      0x100000, 1, 0x900000)] * 2)
        packet.require_live()
        object.__setattr__(packet, 'blob', bytes([1]) * 384)
        with self.assertRaisesRegex(ValueError, 'packet bytes changed'):
            packet.require_live()
        object.__setattr__(packet, 'blob', bytes(384))
        self.wrapper._plan_info[5] += 16
        with self.assertRaisesRegex(ValueError, 'plan'):
            packet.require_live()
        self.wrapper._plan_info[5] -= 16
        self.alibi = Tensor(0xa00000, 'float32', (16,), (1,))
        with self.assertRaisesRegex(ValueError, 'alibi'):
            packet.require_live()

    def test_wrong_rank_storage_and_expired_owner_rejected(self):
        self.kv = (Tensor(0x100000, 'bfloat16', (100, 2, 128), (512, 128, 1)),
                   self.kv[1])
        with self.assertRaisesRegex(ValueError, 'KV layout'):
            self.build()
        self.kv = (Tensor(0x100000, 'bfloat16', (100, 2, 128), (256, 128, 1)),
                   self.kv[1])
        self.lease.live = False
        with self.assertRaisesRegex(ValueError, 'expired'):
            self.build()


if __name__ == '__main__':
    unittest.main()
