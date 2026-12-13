from dataclasses import asdict
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from threading import Event, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from ember.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
from ember.models.qwen3_tp import allocate_qwen3_tp, checkpoint_shards, load_qwen3_tp
from ember.weights.weight_pipeline import WeightPipeline
from ember.weights.packed_weights import read_rank_weights, write_rank_weights
from ember.distributed.config import ParallelConfig


class WeightPipelineTests(unittest.TestCase):
    def test_native_views_describe_tp_stride_offsets_and_vocab_tail(self):
        from ember.weights.native_weights import describe
        source = torch.zeros((9, 32), dtype=torch.bfloat16)[:, 8:16]
        target = torch.zeros((16, 8), dtype=source.dtype)[2:]
        entry = describe(source, target, True, 32)
        self.assertEqual((entry.src, entry.dst), (source.data_ptr(), target.data_ptr()))
        self.assertEqual((entry.rows, entry.width, entry.pitch, entry.padding), (9, 16, 64, 80))
        self.assertEqual(describe(source[:0], target, True, 32).padding, target.nbytes)
        self.assertEqual(describe(source[0], target[0], False, 32).width, 2)
        for src, dst, pad, capacity in [
                (source, target, False, 32), (source, target[:7], True, 32),
                (source.float(), target, True, 32), (source[:, ::2], target[:, :4], True, 32),
                (source, target, True, 15)]:
            with self.assertRaises(ValueError):
                describe(src, dst, pad, capacity)

    def test_rank_packed_weights_match_checkpoint_shards_and_reject_changed_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, archive = root / 'model', root / 'archive'
            source.mkdir(); archive.mkdir()
            config = Qwen3Config(53, 32, 64, 2, 4, 4, 8, 1e-6, 10000.0, True, False)
            torch.manual_seed(71)
            model = Qwen3ForCausalLM(config)
            (source / 'config.json').write_text(json.dumps({'model_type': 'qwen3', **asdict(config)}))
            save_file({n: t.detach().contiguous() for n, t in model.named_parameters()},
                      source / 'model.safetensors')
            group = SimpleNamespace(world_size=4, rank=3)
            actual = allocate_qwen3_tp(source, group, device='cpu', dtype=torch.float32,
                                       decode_fastpath=True)
            stats = write_rank_weights(archive, source, actual,
                checkpoint_shards(source, actual, group, decode_fastpath=True), 3, 4)
            self.assertGreater(stats['bytes'], 0)
            original = list(checkpoint_shards(source, actual, group, decode_fastpath=True))
            packed = list(read_rank_weights(archive, source, actual, 3, 4))
            self.assertEqual(len(original), len(packed))
            for (name, rows, tensor, pad), (got_name, got_rows, got, got_pad) in zip(original, packed):
                self.assertEqual((name, rows, pad), (got_name, got_rows, got_pad))
                torch.testing.assert_close(got, tensor, atol=0, rtol=0)
            (source / 'config.json').write_text((source / 'config.json').read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'differs'):
                list(read_rank_weights(archive, source, actual, 3, 4))

    def test_non_fused_pipeline_is_explicit_and_preserves_disabled_archive(self):
        from dataclasses import replace
        base=ParallelConfig('model',world_size=4,decode_fastpath=True,mode='save',archive='/a')
        self.assertNotIn('overlap_weight_loading',base.compatibility())
        enabled=replace(base,overlap_weight_loading=True)
        self.assertEqual(enabled.compatibility(),replace(enabled,mode='load').compatibility())
        self.assertTrue(replace(enabled,world_size=2).compatibility()['overlap_weight_loading'])
        for values in ({'world_size':3},{'decode_fastpath':False},{'decode_fusion':True},{'mode':'native'}):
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

    def test_transfer_thread_completes_before_weight_use(self):
        model = torch.nn.Linear(4, 12, bias=False)
        def shards():
            yield 'weight', slice(None), torch.ones(12, 4), False
        pipe = WeightPipeline(model, shards(), chunk_bytes=16).start()
        with patch('torch.cuda.Stream', return_value=object()), \
                patch('torch.cuda.set_device'), \
                patch('torch.cuda.stream', return_value=nullcontext()):
            pipe.start_transfer(0)
            pipe.finish_transfer()
        torch.testing.assert_close(model.weight, torch.ones_like(model.weight), atol=0, rtol=0)
        self.assertFalse(pipe.transfer_thread.is_alive())
        self.assertEqual(pipe.metrics['host_staging_live_bytes'], 0)

    def test_transfer_thread_propagates_checkpoint_error(self):
        model = torch.nn.Linear(4, 12, bias=False)
        def shards():
            raise OSError('checkpoint read failed')
            yield
        pipe = WeightPipeline(model, shards(), chunk_bytes=16).start()
        with patch('torch.cuda.Stream', return_value=object()), \
                patch('torch.cuda.set_device'), \
                patch('torch.cuda.stream', return_value=nullcontext()):
            pipe.start_transfer(0)
            with self.assertRaisesRegex(OSError, 'checkpoint read failed'):
                pipe.finish_transfer()
        self.assertFalse(pipe.transfer_thread.is_alive())
        self.assertEqual(pipe.metrics['host_staging_live_bytes'], 0)


if __name__ == '__main__':
    unittest.main()
