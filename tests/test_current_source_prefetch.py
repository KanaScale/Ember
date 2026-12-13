"""CPU coverage for snapshot identity and the actual lookahead dependency."""
import hashlib
from pathlib import Path
import shutil
import tempfile
import threading
import os
import unittest
from unittest.mock import patch

from ember.research.representative_graph_source import read_representative_graph
from experiments.current_graph_sources import read_source, verify_source, prepared_operator_source
from experiments.current_source_prefetch import CurrentSourcePrefetch, _prepare
from experiments.current_source_prefetch import (
    start_early_source_preparation, take_early_source_preparation, _close_unclaimed_early,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'experiments/results'


class SourcePrefetchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        inputs = {
            'graph_63_FULL_t1_r1_UX_pcN.cugraph': RESULTS / 'h20-2026-11-30-s1-single-bucket-oracle/graph_63_FULL_t1_r1_UX_pcN.cugraph',
            'ember-gemm-calls-63.json': RESULTS / 'h20-2026-11-30-s1-single-bucket-oracle/ember-gemm-calls-63.json',
            'semantic-recipe-63.json': RESULTS / 'h20-2026-11-30-graph63-attention-packet/semantic-recipes.json',
        }
        for name, path in inputs.items():
            shutil.copyfile(path, self.root / name)
        self.graph = read_representative_graph(
            self.root / 'graph_63_FULL_t1_r1_UX_pcN.cugraph', representative_rank=0)
        self.q = dict(files={n: hashlib.sha256((self.root / n).read_bytes()).hexdigest()
                             for n in inputs}, graph_sha256=self.graph.source_sha256,
                      structural_sha256=self.graph.structural_sha256,
                      nodes=len(self.graph.nodes), counts={'operator': 705})
        self.addCleanup(patch.stopall)
        patch('experiments.current_source_prefetch.qualification', return_value=self.q).start()
        patch('experiments.current_graph_sources.qualification', return_value=self.q).start()

    def test_serial_and_overlap_produce_the_same_sources(self):
        snapshots = []
        for background in (False, True):
            with CurrentSourcePrefetch(self.root, (63,), background=background) as prefetch:
                with prefetch.graph(63) as snapshot:
                    self.assertEqual(snapshot.structure, self.graph)
                    self.assertEqual(prepared_operator_source(63), snapshot.operator_source)
                    self.assertIs(verify_source(63, self.root / 'ember-gemm-calls-63.json'), self.q)
                    snapshots.append(snapshot)
                self.assertIsNone(prepared_operator_source(63))
                self.assertEqual(prefetch.metrics['graphs'], 1)
        self.assertEqual(snapshots[0].files, snapshots[1].files)
        self.assertEqual(snapshots[0].operator_source, snapshots[1].operator_source)

    def test_snapshot_owns_authenticated_bytes_even_after_file_replacement(self):
        path = self.root / 'ember-gemm-calls-63.json'
        original = path.read_bytes()
        with CurrentSourcePrefetch(self.root, (63,)) as prefetch:
            with prefetch.graph(63):
                path.write_bytes(b'changed after snapshot publication')
                self.assertEqual(read_source(63, path), original)
                verify_source(63, path)
                with self.assertRaisesRegex(ValueError, 'graph or directory'):
                    read_source(62, path)
                with self.assertRaisesRegex(ValueError, 'outside qualified'):
                    read_source(63, self.root / 'unlisted.json')
        self.assertNotEqual(read_source(63, path), original)

    def test_corrupt_source_rejects_before_entering_graph(self):
        (self.root / 'ember-gemm-calls-63.json').write_bytes(b'corrupt')
        with CurrentSourcePrefetch(self.root, (63,)) as prefetch:
            with self.assertRaisesRegex(ValueError, 'differs from qualified'):
                with prefetch.graph(63):
                    self.fail('must not publish corrupt snapshot')
        self.assertTrue(prefetch.closed)
        self.assertFalse(prefetch.pending)

    def test_process_source_matches_thread_and_reaps_child(self):
        with CurrentSourcePrefetch(self.root, (63,)) as reference:
            with reference.graph(63) as value:
                expected = value
        with patch.dict(os.environ, {'EMBER_CURRENT_SOURCE_PROCESS': '1'}):
            with CurrentSourcePrefetch(self.root, (63,)) as candidate:
                process = candidate.process_worker.process
                with candidate.graph(63) as actual:
                    self.assertEqual(actual.structure, expected.structure)
                    self.assertEqual(actual.operator_source, expected.operator_source)
                    self.assertEqual(actual.files, expected.files)
        self.assertIsNotNone(process.poll())

    def test_process_source_error_propagates_and_reaps_child(self):
        (self.root / 'ember-gemm-calls-63.json').write_bytes(b'broken')
        with patch.dict(os.environ, {'EMBER_CURRENT_SOURCE_PROCESS': '1'}):
            with CurrentSourcePrefetch(self.root, (63,)) as candidate:
                process = candidate.process_worker.process
                with self.assertRaisesRegex(RuntimeError, 'qualified manifest'):
                    with candidate.graph(63): self.fail('invalid source')
        self.assertIsNotNone(process.poll())

    def test_next_producer_runs_before_current_consumer_exits(self):
        started, release = threading.Event(), threading.Event()
        def prepare(root, index, *spec):
            if index == 62:
                started.set()
                if not release.wait(5):
                    raise TimeoutError('consumer failed to release producer')
            # The second result is deliberately not consumed; no fake graph 62
            # can cross the actual lowering API in this synchronization test.
            return _prepare(root, 63, *spec)
        with patch('experiments.current_source_prefetch._prepare', side_effect=prepare):
            with CurrentSourcePrefetch(self.root, (63, 62)) as prefetch:
                try:
                    with prefetch.graph(63):
                        self.assertTrue(started.wait(5))
                        self.assertEqual(set(prefetch.pending), {62})
                finally:
                    release.set()

    def test_consumer_exception_clears_context_and_closes_worker(self):
        prefetch = CurrentSourcePrefetch(self.root, (63,))
        with self.assertRaisesRegex(RuntimeError, 'consumer failure'):
            with prefetch:
                with prefetch.graph(63):
                    raise RuntimeError('consumer failure')
        self.assertIsNone(prepared_operator_source(63))
        self.assertTrue(prefetch.closed)

    def test_order_and_reuse_are_rejected(self):
        with CurrentSourcePrefetch(self.root, (63,)) as prefetch:
            with self.assertRaisesRegex(ValueError, 'declared order'):
                with prefetch.graph(62): pass
            with prefetch.graph(63): pass
            with self.assertRaisesRegex(ValueError, 'declared order'):
                with prefetch.graph(63): pass

    def test_framework_early_owner_transfers_once_to_the_graph_consumer(self):
        self.addCleanup(_close_unclaimed_early)
        with patch.dict(os.environ, {'EMBER_CURRENT_SOURCE_PREPARATION': 'early',
                                    'EMBER_CURRENT_GRAPH_INDICES': '63',
                                    'EMBER_GRAPH62_ASSETS': str(self.root)}):
            start_early_source_preparation()
            with self.assertRaisesRegex(ValueError, 'already owned'):
                start_early_source_preparation()
            prefetch = take_early_source_preparation(self.root, (63,))
            try:
                with prefetch.graph(63):
                    self.assertEqual(prefetch.metrics['mode'], 'early')
                    self.assertGreaterEqual(prefetch.metrics['framework_lead_seconds'], 0)
            finally:
                prefetch.__exit__(None, None, None)
            with self.assertRaisesRegex(ValueError, 'Framework startup hook'):
                take_early_source_preparation(self.root, (63,))

    def test_fixed_framework_patch_only_inserts_constructor_hook(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('early_overlay',
            ROOT / 'experiments/overlays/source-prefetch/apply_early_source.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        source = self.root / 'runner.py'
        output = self.root / 'patched.py'
        source.write_bytes(b'class ModelRunner:\n    def __init__(self):\n        self.ready = True\n')
        with patch.object(module, 'BASE_SHAS', {hashlib.sha256(source.read_bytes()).hexdigest()}):
            module.patch(source, output, self.root / 'framework.json')
        namespace = {}
        with patch.dict(os.environ, {'EMBER_CURRENT_SOURCE_PREPARATION': 'off'}):
            exec(compile(output.read_bytes(), str(output), 'exec'), namespace)
            self.assertTrue(namespace['ModelRunner']().ready)
        self.assertNotIn(b'start_early_source_preparation', source.read_bytes())


if __name__ == '__main__':
    unittest.main()
