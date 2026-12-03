"""Execute the fixed fork's startup seam with isolated CPU dependencies."""
import ast
import json
from pathlib import Path
import symtable
from types import SimpleNamespace
import unittest


ROOT = (Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' /
        'sglang-static-preparation' / 'python' / 'sglang' / 'srt' /
        'model_executor')


def extract(path, names, class_name=None):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    body = tree.body
    if class_name:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef)
                    and node.name == class_name)
    selected = [node for node in body if isinstance(node, ast.FunctionDef)
                and node.name in names]
    if len(selected) != len(names):
        raise AssertionError('missing fixed fork startup functions')
    return selected


def compiled():
    setup = ROOT / 'model_runner_components' / 'cuda_graph_setup.py'
    runner = ROOT / 'model_runner.py'
    nodes = extract(setup, {'capture_cuda_graphs',
                            '_validate_graph63_startup_smoke',
                            '_capture_graph63_static_smoke'})
    nodes += extract(runner, {'_graph63_static_smoke_requested',
                              '_graph63_startup_marker'})
    nodes += extract(runner, {'_require_graph63_static_inactive',
                              'init_cuda_graphs', 'init_decode_cuda_graph',
                              'ensure_decode_cuda_graphs', 'update_model_fields',
                              'post_capture_resize_kv_pool', 'alloc_memory_pool',
                              '_init_post_memory_pool_components',
                              'init_attention_backends'}, 'ModelRunner')
    tree = ast.Module(body=[ast.ImportFrom(module='__future__',
        names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
    namespace = {'json': json}
    exec(compile(ast.fix_missing_locations(tree), str(setup), 'exec'), namespace)
    return namespace


def fake_runner(trace):
    class StaticRunner:
        def __init__(self, owner, *, prepare_graph63_static_only):
            trace.append('static-runner')
            assert prepare_graph63_static_only is True
            assert owner.graph63_static_prep_phase == 'static-construction'
            self.graph63_static_prepared = True
            self.graph63_capture_complete = False
            self.graph63_static_bucket = ('DECODE', 1, tuple(range(1, 65)), 64, 64, 1)

    return SimpleNamespace(
        device='cuda', gpu_id=1, is_draft_worker=False,
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
        token_to_kv_pool=SimpleNamespace(post_capture_active=False),
        graph63_static_decode_runner=None, graph63_static_prep_attempts=0,
        graph63_static_prep_phase='disabled',
        graph63_decode_capture_calls=0,
        _decode_cuda_graph_runner_cls=lambda: StaticRunner,
        model=object(),
    )


def dependencies(ns, trace, *, fail_at=None, env='1'):
    class GraphSharedOutput:
        @staticmethod
        def create_for_model_runner(owner):
            trace.append('shared-output')
            return object()

    def eager(owner, *, run_warmup):
        trace.append('eager-warmup')
        assert run_warmup
        owner._kernel_warmed_up = True
        return SimpleNamespace()

    def prefill(*, model_runner, eager_runner):
        trace.append('prefill-disabled')
        return SimpleNamespace(runner=eager_runner)

    def finalize(owner):
        trace.append('finalize')
        if fail_at == 'finalize':
            raise RuntimeError('injected finalize failure')

    markers = []
    ns.update(
        os=SimpleNamespace(environ={'EMBER_GRAPH63_STATIC_PREP_SMOKE': env}),
        get_exec=lambda: SimpleNamespace(moe=SimpleNamespace(is_ep_scale_joiner=False)),
        get_parallel=lambda: SimpleNamespace(tp_rank=1),
        logger=SimpleNamespace(info=lambda fmt, *args: markers.append(fmt % args)),
        _markers=markers,
        current_platform=SimpleNamespace(capabilities=SimpleNamespace(graph_capture=True)),
        check_cuda_graph_backend=lambda phase, backend: True,
        Phase=SimpleNamespace(PREFILL='prefill'),
        Backend=SimpleNamespace(DISABLED='disabled'),
        GraphSharedOutput=GraphSharedOutput,
        EagerRunner=eager,
        refresh_deep_gemm_layout_memory_budget=lambda owner: trace.append('budget'),
        capture_prefill_graph=prefill,
        finalize_cuda_graph_capture=finalize,
        GraphCapture=lambda **kwargs: SimpleNamespace(**kwargs),
        CudaGraphsCapture=lambda **kwargs: SimpleNamespace(
            **kwargs, memory_usage={}, time_usage={}),
        prebuild_deepep_v2_buffer=lambda **kwargs: trace.append('post-setup'),
    )


class Graph63StartupSmokeEntryTests(unittest.TestCase):
    def test_model_runner_init_uses_module_os_before_static_opt_in(self):
        source = (ROOT / 'model_runner.py').read_text(encoding='utf-8')
        module = symtable.symtable(source, 'model_runner.py', 'exec')
        runner = next(child for child in module.get_children()
                      if child.get_name() == 'ModelRunner')
        init = next(child for child in runner.get_children()
                    if child.get_name() == '__init__')
        self.assertFalse(init.lookup('os').is_local())

    def setUp(self):
        self.ns = compiled()
        self.trace = []
        dependencies(self.ns, self.trace)
        self.owner = fake_runner(self.trace)
        self.owner._require_graph63_static_inactive = lambda operation: self.ns[
            '_require_graph63_static_inactive'](self.owner, operation)

    def test_opt_in_normal_startup_keeps_static_owner_separate(self):
        self.ns['init_cuda_graphs'](self.owner)
        self.assertEqual(self.trace,
            ['shared-output', 'eager-warmup', 'budget', 'prefill-disabled',
             'static-runner', 'finalize', 'post-setup'])
        self.assertEqual(self.owner.graph63_static_prep_phase, 'static-prepared')
        self.assertEqual(self.owner.graph63_static_prep_attempts, 1)
        self.assertIsNotNone(self.owner.graph63_static_decode_runner)
        self.assertIsNone(self.owner.decode_cuda_graph_runner)
        self.assertFalse(self.owner.decode_cuda_graph_captured)
        self.assertEqual(self.owner.decode_cuda_graph_capture_bs, [])
        label, payload = self.ns['_markers'][0].split(' ', 1)
        self.assertEqual(label, 'EMBER_GRAPH63_STATIC_PREP')
        marker = json.loads(payload)
        self.assertEqual((marker['tp_rank'], marker['gpu_id'], marker['target_bs']),
                         (1, 1, 1))
        self.assertEqual(marker['capture_bs'], list(range(1, 65)))
        self.assertEqual(marker['static_prep_attempts'], 1)
        self.assertEqual(marker['graph63_decode_capture_calls'], 0)
        self.assertTrue(marker['graph63_static_prepared'])
        self.assertFalse(marker['graph63_capture_complete'])
        self.assertFalse(marker['decode_cuda_graph_captured'])
        self.assertTrue(marker['eager_warmup_invoked'])
        with self.assertRaisesRegex(RuntimeError, 'repeated graph initialization'):
            self.ns['init_cuda_graphs'](self.owner)

    def test_default_startup_still_passes_full_capture_request(self):
        dependencies(self.ns, self.trace, env='0')
        captured = SimpleNamespace(capture_bs=[1])
        self.ns['capture_cuda_graphs'] = lambda **kwargs: (
            self.trace.append(kwargs['prepare_graph63_static_only']) or
            setattr(kwargs['model_runner'], 'graph63_decode_capture_calls', 1) or
            SimpleNamespace(eager_runner=object(),
                prefill=SimpleNamespace(runner=object()),
                decode=SimpleNamespace(runner=captured),
                memory_usage={}, time_usage={}))
        self.ns['init_cuda_graphs'](self.owner)
        self.assertEqual(self.trace[0], False)
        self.assertIs(self.owner.decode_cuda_graph_runner, captured)
        self.assertTrue(self.owner.decode_cuda_graph_captured)
        self.assertEqual(self.owner.graph63_static_prep_attempts, 0)
        label, payload = self.ns['_markers'][0].split(' ', 1)
        self.assertEqual(label, 'EMBER_GRAPH63_DECODE_CAPTURE')
        self.assertTrue(json.loads(payload)['decode_cuda_graph_captured'])
        self.assertEqual(json.loads(payload)['graph63_decode_capture_calls'], 1)

        trace = []
        owner = fake_runner(trace)
        owner._require_graph63_static_inactive = lambda operation: self.ns[
            '_require_graph63_static_inactive'](owner, operation)
        dependencies(self.ns, trace, env='0')
        self.ns['os'].environ.clear()
        self.ns['capture_cuda_graphs'] = lambda **kwargs: SimpleNamespace(
            eager_runner=object(), prefill=SimpleNamespace(runner=object()),
            decode=SimpleNamespace(runner=captured),
            memory_usage={}, time_usage={})
        self.ns['init_cuda_graphs'](owner)
        self.assertEqual(self.ns['_markers'], [])

    def test_invalid_mode_or_config_fails_before_warmup(self):
        for change in (
            lambda o: setattr(o, 'device', 'cpu'),
            lambda o: setattr(o, 'is_draft_worker', True),
            lambda o: setattr(o.token_to_kv_pool, 'post_capture_active', True),
        ):
            with self.subTest(change=change):
                trace = []
                owner = fake_runner(trace)
                change(owner)
                with self.assertRaisesRegex(ValueError, 'fresh decode startup'):
                    self.ns['_capture_graph63_static_smoke'](
                        model_runner=owner, capture_decode_cuda_graph=True,
                        finalize=True, defer_distributed_setup=False)
                self.assertEqual(trace, [])
                self.assertEqual(owner.graph63_static_prep_attempts, 0)
        with self.assertRaisesRegex(ValueError, 'fresh decode startup'):
            self.ns['_capture_graph63_static_smoke'](
                model_runner=self.owner, capture_decode_cuda_graph=False,
                finalize=True, defer_distributed_setup=False)
        with self.assertRaisesRegex(ValueError, 'must be 0 or 1'):
            self.ns['_graph63_static_smoke_requested'](
                {'EMBER_GRAPH63_STATIC_PREP_SMOKE': 'yes'})

    def test_failure_never_publishes_static_owner(self):
        dependencies(self.ns, self.trace, fail_at='finalize')
        with self.assertRaisesRegex(RuntimeError, 'injected finalize'):
            self.ns['init_cuda_graphs'](self.owner)
        self.assertIsNone(self.owner.graph63_static_decode_runner)
        self.assertEqual(self.owner.graph63_static_prep_phase, 'failed')
        self.assertEqual(self.owner.graph63_static_prep_attempts, 1)
        with self.assertRaisesRegex(RuntimeError, 'repeated graph initialization'):
            self.ns['init_cuda_graphs'](self.owner)

        trace = []
        owner = fake_runner(trace)
        owner._require_graph63_static_inactive = lambda operation: self.ns[
            '_require_graph63_static_inactive'](owner, operation)
        dependencies(self.ns, trace)
        self.ns['prebuild_deepep_v2_buffer'] = lambda **kwargs: (_ for _ in ()).throw(
            RuntimeError('injected post-setup failure'))
        with self.assertRaisesRegex(RuntimeError, 'injected post-setup'):
            self.ns['init_cuda_graphs'](owner)
        self.assertIsNone(owner.graph63_static_decode_runner)
        self.assertEqual(owner.graph63_static_prep_phase, 'failed')

    def test_role_switch_recapture_model_update_and_resize_reject(self):
        self.ns['init_cuda_graphs'](self.owner)
        for name, args, kwargs in (
            ('init_decode_cuda_graph', (), {}),
            ('ensure_decode_cuda_graphs', (), {}),
            ('post_capture_resize_kv_pool', (), {}),
            ('alloc_memory_pool', (), {}),
            ('_init_post_memory_pool_components', (), {}),
            ('init_attention_backends', (), {}),
            ('update_model_fields', (object(),),
             dict(model_path='x', load_format='x', load_config=object())),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(RuntimeError, 'graph 63 static owner'):
                    self.ns[name](self.owner, *args, **kwargs)


if __name__ == '__main__':
    unittest.main()
