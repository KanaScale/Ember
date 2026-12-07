from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from threading import Event, get_ident
from types import SimpleNamespace
import unittest

import torch
from safetensors.torch import save_file

from ember.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
from ember.models.qwen3_tp import allocate_qwen3_tp, checkpoint_shards, load_qwen3_tp
from ember.weight_pipeline import WeightPipeline
from ember.tp_contract import TPConfig


class WeightPipelineTests(unittest.TestCase):
    def test_non_fused_pipeline_is_explicit_and_preserves_disabled_archive(self):
        from dataclasses import replace
        base=TPConfig('model',world_size=4,decode_fastpath=True,mode='save',archive='/a')
        self.assertNotIn('overlap_weight_loading',base.compatibility())
        enabled=replace(base,overlap_weight_loading=True)
        self.assertEqual(enabled.compatibility(),replace(enabled,mode='load').compatibility())
        for values in ({'world_size':2},{'decode_fastpath':False},{'decode_fusion':True},{'mode':'native'}):
            with self.assertRaises(ValueError):replace(enabled,**values)

    def test_packed_tied_padded_rank_shards_match_sequential_loader(self):
        for tied in (False, True):
            with self.subTest(tied=tied), tempfile.TemporaryDirectory() as temp:
                p = Path(temp)
                config = Qwen3Config(53, 32, 64, 2, 4, 4, 8, 1e-6, 10000.0, True, tied)
                torch.manual_seed(71)
                model = Qwen3ForCausalLM(config)
                (p/'config.json').write_text(json.dumps({'model_type': 'qwen3', **asdict(config)}))
                save_file({n:t.detach().contiguous() for n,t in model.named_parameters()}, p/'model.safetensors')
                for rank in (0, 3):
                    group = SimpleNamespace(world_size=4, rank=rank)
                    reference = load_qwen3_tp(p, group, device='cpu', dtype=torch.float32, decode_fastpath=True)
                    actual = allocate_qwen3_tp(p, group, device='cpu', dtype=torch.float32, decode_fastpath=True)
                    pointers = {n:t.data_ptr() for n,t in actual.named_parameters()}
                    reader_threads = set()
                    def shards():
                        reader_threads.add(get_ident())
                        yield from checkpoint_shards(p, actual, group, decode_fastpath=True)
                    pipe = WeightPipeline(actual, shards(), chunk_bytes=512).start()
                    pipe.consume()
                    self.assertNotIn(get_ident(), reader_threads)
                    self.assertFalse(pipe.thread.is_alive())
                    self.assertEqual(pointers, {n:t.data_ptr() for n,t in actual.named_parameters()})
                    for name, value in actual.state_dict().items():
                        torch.testing.assert_close(value, reference.state_dict()[name], atol=0, rtol=0)
                    self.assertGreater(pipe.metrics['chunks'], len(pointers))
                    self.assertEqual(pipe.metrics['host_staging_bytes'], 1024)
                    self.assertEqual(pipe.metrics['host_staging_live_bytes'], 0)
                    self.assertFalse(pipe.slots)
                    self.assertFalse(pipe.resources.provider.tensors)
                    self.assertEqual(len(pipe.metrics['resource_contract']['slots']),2)

    def test_cancellation_unblocks_full_staging_queue(self):
        model = torch.nn.Linear(4, 12, bias=False)
        staged = Event()
        def shards():
            yield 'weight', slice(None), torch.ones(12, 4), False
            staged.set()
        pipe = WeightPipeline(model, shards(), chunk_bytes=16).start()
        pipe.close()
        self.assertFalse(pipe.thread.is_alive())
        self.assertFalse(pipe.slots)
        self.assertFalse(pipe.resources.provider.tensors)

    def test_reader_failure_is_propagated_without_replacing_storage(self):
        model = torch.nn.Linear(4, 12, bias=False)
        pointer = model.weight.data_ptr()
        def shards():
            yield 'weight', slice(None), torch.ones(12, 4), False
            raise OSError('checkpoint read failed')
        pipe = WeightPipeline(model, shards(), chunk_bytes=16).start()
        with self.assertRaisesRegex(OSError, 'checkpoint read failed'):
            pipe.consume()
        self.assertFalse(pipe.thread.is_alive())
        self.assertEqual(pointer, model.weight.data_ptr())
        self.assertFalse(pipe.slots)
        self.assertFalse(pipe.resources.provider.tensors)


if __name__ == '__main__':
    unittest.main()
