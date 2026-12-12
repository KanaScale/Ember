import os
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from ember.tp_collective import TPCollective
from ember.tp_contract import TPConfig


class SingleWorkerTests(unittest.TestCase):
    def test_single_worker_save_load_contract(self):
        options = dict(world_size=1, archive='/archive', decode_fastpath=True,
                       overlap_weight_loading=True, attention='flashinfer',
                       dtype='bfloat16')
        with patch.dict(os.environ, EMBER_NONFUSED_INIT_PLAN='1'):
            save = TPConfig('model', mode='save', **options)
            load = TPConfig('model', mode='load', **options)
            self.assertTrue(save.uses_init_plan)
            self.assertEqual(save.compatibility(), load.compatibility())
            from ember.execution_backend import initialization_contract
            self.assertEqual(initialization_contract(load).backend, 'bf16-paged-tp1')
        with self.assertRaises(ValueError):
            TPConfig('model', world_size=1, decode_fastpath=True, decode_fusion=True)

    def test_single_worker_collective_is_local(self):
        collective = TPCollective.__new__(TPCollective)
        collective.world_size = 1
        collective.buffer = torch.empty(16)
        collective.fastpath = True
        collective.use_push = False
        collective.push = None
        collective.borrow_reduce_output = False
        collective.ready = True
        x = torch.arange(6, dtype=torch.float32).view(2, 3)
        w = torch.arange(12, dtype=torch.float32).view(4, 3)
        self.assertTrue(torch.equal(collective.linear_reduce(x, w), F.linear(x, w)))
        self.assertIs(collective.all_reduce(x), x)
        self.assertTrue(torch.equal(collective.all_gather(x), x.unsqueeze(0)))
        self.assertTrue(torch.equal(collective.full_logits(x), x.unsqueeze(0)))
        self.assertEqual(collective.pointers(), {'tp:buffer': collective.buffer.data_ptr()})

    def test_single_worker_full_prefill_contract(self):
        flags = dict(world_size=1, archive='/archive', mode='save',
                     max_batch=4, max_context=4096, num_blocks=1025,
                     decode_fastpath=True, attention='flashinfer',
                     activation_arena=True, operator_resources=True,
                     prefill_decode_overlap=True, worker_prepare_overlap=True,
                     prefill_graphs=True, prefill_tail_graphs=True,
                     prefill_qkv_fusion=True, prefill_kv_only=True,
                     coalesce_prefill=True, prefill_token_relay=True,
                     mixed_forward=True, overlap_weight_loading=True)
        with patch.dict(os.environ, EMBER_NONFUSED_INIT_PLAN='1', EMBER_PREFILL_INIT_PLAN='1'):
            save = TPConfig('model', **flags)
            load = TPConfig('model', **{**flags, 'mode': 'load'})
            self.assertEqual(save.compatibility(), load.compatibility())
            from ember.execution_backend import initialization_contract
            self.assertEqual(initialization_contract(save).revision, 2)


if __name__ == '__main__':
    unittest.main()
