"""Exercise the fixed fork's real backend construction argument flow on CPU."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


SOURCE = (Path(__file__).resolve().parents[1] / 'tests/fixtures/'
          'sglang-static-preparation/python/sglang/srt/model_executor/'
          'model_runner_components/attention_backend_setup.py')


def load_factory(namespace):
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
              and node.name == 'build_attention_backends')
    # The fork's type import is supplied by the CPU fixture. Other imports are
    # inside branches that this fixed Qwen3/FlashInfer case never takes.
    fn.body = [node for node in fn.body if not isinstance(node, ast.ImportFrom)]
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    exec(compile(module, str(SOURCE), 'exec'), namespace)
    return namespace['build_attention_backends']


class Graph63WorkspaceFactoryTests(unittest.TestCase):
    def test_opt_in_reaches_primary_flashinfer_backend_constructor(self):
        observed = []
        ns = {
            'ModelRunner': object,
            'AttentionArch': SimpleNamespace(SSM='ssm'),
            'ResolvedAttentionBackendStr': lambda **kw: SimpleNamespace(**kw),
            'AttentionBackends': lambda **kw: SimpleNamespace(**kw),
            'get_exec': lambda: SimpleNamespace(overlap=SimpleNamespace(
                enable_two_batch_overlap=False)),
            '_build_resolved_backend': lambda **kw: observed.append(
                kw['init_new_workspace']) or SimpleNamespace(),
        }
        factory = load_factory(ns)
        runner = SimpleNamespace(
            device='cpu', model_config=SimpleNamespace(attention_arch='dense'),
            prefill_attention_backend_str='flashinfer',
            decode_attention_backend_str='flashinfer',
            is_draft_worker=False, draft_attention_backend=None,
            graph63_explicit_workspace=True)
        self.assertIsNotNone(factory(model_runner=runner).attn_backend)
        runner.graph63_explicit_workspace = False
        self.assertIsNotNone(factory(model_runner=runner).attn_backend)
        self.assertEqual(observed, [True, False])


if __name__ == '__main__':
    unittest.main()
