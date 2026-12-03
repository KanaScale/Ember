"""Execute isolated methods from the fixed fork without importing CUDA/SGLang.

The constructor's external dependencies require a real installation; these
tests exercise its new pure gate and finalization/replay guards themselves.
"""
import ast
import contextlib
from pathlib import Path
from types import SimpleNamespace
import unittest


SOURCE = (Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' /
          'sglang-static-preparation' / 'python' / 'sglang' / 'srt' /
          'model_executor' / 'runner' / 'decode_cuda_graph_runner.py')


def methods():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'DecodeCudaGraphRunner')
    wanted = {'_validate_graph63_static_request', '_validate_graph63_static_bucket',
              '_validate_graph63_flashinfer_graph_state',
              '_finish_graph63_static_prep', 'can_run_graph', 'execute',
              'capture'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in wanted]
    nodes += [n for n in cls.body if isinstance(n, ast.FunctionDef)
              and n.name in wanted]
    module = ast.Module(body=[ast.ImportFrom(module='__future__',
        names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
    namespace = {'model_capture_mode': contextlib.nullcontext,
                 'CUDA_GRAPH_CAPTURE_FAILED_MSG': 'capture failure'}
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), 'exec'), namespace)
    return namespace


class FlashInferAttnBackend:
    def __init__(self, wrappers=1):
        self.num_wrappers = wrappers
        self.max_context_len = 16
        self.workspace_buffer = Buffer(32, 'torch.uint8')
        self.kv_indptr = [Buffer(65, 'torch.int32') for _ in range(wrappers)]
        self.kv_last_page_len = Buffer(64, 'torch.int32')
        self.cuda_graph_kv_indices = [Buffer(64 * 16, 'torch.int32')
                                      for _ in range(wrappers)]
        self.decode_cuda_graph_metadata = {}


class Buffer:
    def __init__(self, elements, dtype, device='cuda:1'):
        self.elements = elements
        self.dtype = dtype
        self.device = device

    def numel(self):
        return self.elements


def request():
    config = SimpleNamespace(dtype='torch.bfloat16', hidden_size=5120,
        vocab_size=151936, quantization=None,
        hf_config=SimpleNamespace(model_type='qwen3',
                                                     num_hidden_layers=64))
    model = SimpleNamespace(model_config=config, is_draft_worker=False,
        lora_manager=None,
        spec_algorithm=SimpleNamespace(is_none=lambda: True))
    return model, FlashInferAttnBackend(), SimpleNamespace(
        tp_size=4, pp_size=1, dp_size=1, attn_dp_size=1,
        attn_cp_size=1, dcp_size=1)


def standin():
    owner = SimpleNamespace(model=object(), token_to_kv_pool=object(),
                            req_to_token_pool=object(), graph_shared_output=object(),
                            graph63_decode_capture_calls=0)
    runner = SimpleNamespace(model_runner=owner,
        buffers=SimpleNamespace(next_token_logits_buffer=object()),
        buffer_registry=object(), attn_backend=FlashInferAttnBackend(),
        capture_bs=list(range(1, 65)),
        capture_forward_mode=SimpleNamespace(name='DECODE'),
        max_bs=64, max_num_token=64, captured_req_width=1, captures=0)
    def capture():
        runner.captures += 1
        owner.graph63_decode_capture_calls += 1
    runner.capture = capture
    return runner


class Graph63CaptureFreePrepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = methods()

    def test_fixed_request_gate(self):
        model, backend, parallel = request()
        check = self.code['_validate_graph63_static_request']
        def validate(model, backend, parallel, *, compile=False, padding=True,
                     overlap=False, decode_backend='full'):
            return check(model, backend, parallel, compile, padding,
                         overlap, decode_backend)
        self.assertIsNone(validate(model, backend, parallel))
        cases = [
            lambda: setattr(model.model_config, 'vocab_size', 50000),
            lambda: setattr(model.model_config.hf_config, 'num_hidden_layers', 32),
            lambda: setattr(model.model_config, 'quantization', 'fp8'),
            lambda: setattr(model, 'lora_manager', object()),
            lambda: setattr(parallel, 'tp_size', 2),
            lambda: setattr(parallel, 'dp_size', 2),
            lambda: setattr(parallel, 'attn_dp_size', 2),
            lambda: setattr(parallel, 'attn_cp_size', 2),
            lambda: setattr(parallel, 'dcp_size', 2),
            lambda: setattr(model, 'is_draft_worker', True),
        ]
        for change in cases:
            with self.subTest(change=change):
                model, backend, parallel = request()
                change()
                with self.assertRaisesRegex(ValueError, 'graph 63'):
                    validate(model, backend, parallel)
        model, backend, parallel = request()
        for options in ({'compile': True}, {'padding': False},
                        {'overlap': True}, {'decode_backend': 'breakable'}):
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, 'graph 63'):
                    validate(model, backend, parallel, **options)

    def test_bucket_gate_keeps_the_64_bucket_source_layout(self):
        check = self.code['_validate_graph63_static_bucket']
        decode = SimpleNamespace(name='DECODE')
        self.assertIsNone(check(decode, list(range(1, 65)), 1))
        for mode, buckets, width in ((decode, [2, 3], 1),
                                     (decode, [1, 2], 1),
                                     (decode, [1, 2], 2),
                                     (SimpleNamespace(name='TARGET_VERIFY'),
                                      list(range(1, 65)), 1)):
            with self.subTest(mode=mode.name, buckets=buckets, width=width):
                with self.assertRaisesRegex(ValueError, 'decode buckets 1..64'):
                    check(mode, buckets, width)

    def test_default_finalizer_captures_and_opt_in_stops_before_capture(self):
        finish = self.code['_finish_graph63_static_prep']
        normal = standin()
        finish(normal, False)
        self.assertEqual(normal.captures, 1)
        self.assertEqual(normal.model_runner.graph63_decode_capture_calls, 1)
        self.assertTrue(normal.graph63_capture_complete)
        self.assertFalse(normal.graph63_static_prepared)

        prepared = standin()
        finish(prepared, True)
        self.assertEqual(prepared.captures, 0)
        self.assertEqual(prepared.model_runner.graph63_decode_capture_calls, 0)
        self.assertTrue(prepared.graph63_static_prepared)
        self.assertFalse(prepared.graph63_capture_complete)
        self.assertEqual(prepared.graph63_static_bucket,
                         ('DECODE', 1, tuple(range(1, 65)), 64, 64, 1))
        self.assertIs(prepared.graph63_static_owners[0], prepared.model_runner.model)
        self.assertIs(prepared.graph63_static_owners[3], prepared.buffers)

    def test_incomplete_static_resources_fail_and_replay_is_rejected(self):
        finish = self.code['_finish_graph63_static_prep']
        changes = [
            lambda r: setattr(r, 'buffer_registry', None),
            lambda r: setattr(r.model_runner, 'model', None),
            lambda r: setattr(r.model_runner, 'token_to_kv_pool', None),
            lambda r: setattr(r.model_runner, 'req_to_token_pool', None),
            lambda r: setattr(r.buffers, 'next_token_logits_buffer', None),
            lambda r: delattr(r.attn_backend, 'cuda_graph_kv_indices'),
            lambda r: setattr(r.attn_backend, 'cuda_graph_kv_indices', []),
            lambda r: setattr(r.attn_backend, 'kv_indptr', []),
            lambda r: setattr(r.attn_backend, 'workspace_buffer', None),
            lambda r: setattr(r.attn_backend, 'kv_last_page_len', None),
            lambda r: setattr(r.attn_backend.cuda_graph_kv_indices[0], 'elements', 1),
        ]
        for change in changes:
            with self.subTest(change=change):
                prepared = standin()
                change(prepared)
                with self.assertRaisesRegex(ValueError, 'incomplete'):
                    finish(prepared, True)
                self.assertEqual(prepared.captures, 0)
                self.assertFalse(prepared.graph63_static_prepared)

        prepared = standin()
        finish(prepared, True)
        self.assertFalse(self.code['can_run_graph'](prepared, object()))
        with self.assertRaisesRegex(RuntimeError, 'no captured replay graph'):
            self.code['execute'](prepared, object())

    def test_capture_entry_count_is_monotonic_including_failed_attempt(self):
        owner = SimpleNamespace(model=object(), graph63_decode_capture_calls=0)
        runner = SimpleNamespace(model_runner=owner,
            model_context=contextlib.nullcontext,
            _capture=lambda: None)
        adapter = SimpleNamespace(enabled=False,
            capture_scope=lambda **kwargs: contextlib.nullcontext())
        self.code['get_foundry_adapter'] = lambda: adapter
        self.code['flashinfer_tactics_cache_for_persistence'] = lambda owner: None
        capture = self.code['capture']
        capture(runner)
        capture(runner)
        self.assertEqual(owner.graph63_decode_capture_calls, 2)
        def fail():
            raise RuntimeError('injected capture failure')
        runner._capture = fail
        with self.assertRaisesRegex(RuntimeError, 'injected capture failure'):
            capture(runner)
        self.assertEqual(owner.graph63_decode_capture_calls, 3)


if __name__ == '__main__':
    unittest.main()
