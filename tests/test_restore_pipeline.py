from contextlib import nullcontext
from pathlib import Path
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import unittest

from ember.graphs.graph_manager import GraphManager
from ember.graphs.init_contract import InitContract, InitResource, BoundInitPlan
CONTRACT = InitContract('test-backend', 1, (InitResource('workspace', 'rebuild'),))
from ember.graphs.restore_init import configure_runtime, record_initialization, restore_initialization


class RestorePipelineTests(unittest.TestCase):
    def test_runtime_policy_overrides_old_ablation_environment(self):
        with patch.dict(os.environ, FOUNDRY_EXEC_POOL_PREWARM='0',
                        FOUNDRY_PER_GRAPH_READY='0', FOUNDRY_EXEC_POOL_PREWARM_MEMORY='1'):
            configure_runtime()
            self.assertEqual(os.environ['FOUNDRY_EXEC_POOL_PREWARM'], '1')
            self.assertEqual(os.environ['FOUNDRY_PER_GRAPH_READY'], '1')
            self.assertEqual(os.environ['FOUNDRY_EXEC_POOL_PREWARM_MEMORY'], '0')

    def test_metadata_checks_compatibility_before_initialization(self):
        manager = object.__new__(GraphManager)
        manager.init_plan = BoundInitPlan(CONTRACT, Mock(), Mock())
        manager.mode, manager.archive, manager.capture_stream = 'load', Path('/archive'), object()
        manager.materialize_seconds = {}
        weights = SimpleNamespace(close=Mock())
        foundry = SimpleNamespace(graph=SimpleNamespace(), preallocate_cublas_workspaces=lambda: None)
        with patch.dict(sys.modules, foundry=foundry), patch('torch.cuda.stream', return_value=nullcontext()), \
                patch('ember.graphs.graph_manager.validate_ember_archive_runtime',
                      return_value={'compatibility': {'rank': 0}, 'restore_init_plan': {}}) as validate, \
                patch('ember.graphs.restore_init.restore_initialization') as initialize:
            with self.assertRaisesRegex(ValueError, 'configuration differ'):
                manager._materialize_pipeline({'rank': 1}, weights)
        validate.assert_called_once()
        initialize.assert_not_called()
        weights.close.assert_called_once()

    def test_init_plan_records_window_and_replays_real_events(self):
        ops = SimpleNamespace(get_current_alloc_offset=lambda: 100, native_record_begin=Mock(),
            native_record_abort=Mock(), init_record_end=Mock(return_value='{"events":{"events":[]},"end_offset":200}'),
            init_record_replay=Mock())
        with patch('ember.graphs.restore_init.torch', SimpleNamespace(ops=SimpleNamespace(foundry=ops))):
            plan = record_initialization(Mock(), CONTRACT)
            self.assertEqual(plan['memory']['start_offset'], 100)
            self.assertEqual(plan['memory']['end_offset'], 200)
            restore_initialization(plan, CONTRACT)
        ops.native_record_begin.assert_called_once()
        ops.init_record_replay.assert_called_once()
        ops.native_record_abort.assert_not_called()

    def test_init_record_failure_closes_hook_window(self):
        ops = SimpleNamespace(get_current_alloc_offset=lambda: 100, native_record_begin=Mock(),
                              native_record_abort=Mock(), init_record_end=Mock())
        with patch('ember.graphs.restore_init.torch', SimpleNamespace(ops=SimpleNamespace(foundry=ops))), \
                self.assertRaisesRegex(RuntimeError, 'warmup failed'):
            record_initialization(Mock(side_effect=RuntimeError('warmup failed')), CONTRACT)
        ops.native_record_abort.assert_called_once()
        ops.init_record_end.assert_not_called()

    def test_load_never_forwards_unfilled_weights_and_handover_precedes_fill(self):
        order = []
        manager = object.__new__(GraphManager)
        manager.init_plan = BoundInitPlan(CONTRACT, Mock(), Mock())
        manager.mode, manager.archive = 'load', Path('/archive')
        manager.capture_stream = object()
        manager.materialize_seconds = {}
        manager.entries = {1: object(), 2: object()}
        manager.cache = SimpleNamespace(key=Mock(), value=Mock())
        manager._warmup = Mock(side_effect=AssertionError('LOAD executed a forward'))
        manager._restore_started = 0.0
        manager._start_restore_foundry = lambda identity, **kw: order.append('start-build') or object()
        manager._finish_restore_foundry = lambda pending: order.append('handover')
        weights = SimpleNamespace(start=lambda: order.append('start-cpu'),
                                  consume=lambda: order.append('fill-data'),
                                  close=lambda: order.append('close'), metrics={})
        foundry = SimpleNamespace(graph=SimpleNamespace(), preallocate_cublas_workspaces=lambda: None)
        record = {'compatibility': {}, 'restore_init_plan': {'memory': 'actual-events'}}
        with patch.dict(sys.modules, foundry=foundry), patch('torch.cuda.stream', return_value=nullcontext()), \
                patch('ember.graphs.graph_manager.validate_ember_archive_runtime', return_value=record), \
                patch('ember.graphs.restore_init.restore_initialization', side_effect=lambda p, c: order.append('init-replay')):
            manager.init_plan.reset = lambda: order.append('reset-state')
            manager._materialize_pipeline({}, weights)
        self.assertEqual(order, ['init-replay', 'reset-state', 'start-cpu', 'start-build',
                                 'handover', 'fill-data', 'close'])
        manager._warmup.assert_not_called()
        self.assertEqual(manager.materialize_seconds['warmup_forward_calls'], 0)

    def test_build_failure_cancels_cpu_reader_and_never_fills_or_publishes(self):
        manager = object.__new__(GraphManager)
        manager.init_plan = BoundInitPlan(CONTRACT, Mock(), Mock())
        manager.mode, manager.archive, manager.capture_stream = 'load', Path('/archive'), object()
        manager.materialize_seconds = {}
        manager.cache = SimpleNamespace(key=Mock(), value=Mock())
        manager._start_restore_foundry = Mock(side_effect=RuntimeError('build failed'))
        manager._finish_restore_foundry = Mock()
        weights = SimpleNamespace(start=Mock(), consume=Mock(), close=Mock(), metrics={})
        foundry = SimpleNamespace(graph=SimpleNamespace(), preallocate_cublas_workspaces=lambda: None)
        with patch.dict(sys.modules, foundry=foundry), patch('torch.cuda.stream', return_value=nullcontext()), \
                patch('ember.graphs.graph_manager.validate_ember_archive_runtime', return_value={
                    'compatibility': {}, 'restore_init_plan': {}}), \
                patch('ember.graphs.restore_init.restore_initialization'), self.assertRaisesRegex(RuntimeError, 'build failed'):
            manager._materialize_pipeline({}, weights)
        weights.close.assert_called_once()
        weights.consume.assert_not_called()
        manager._finish_restore_foundry.assert_not_called()

    def test_load_reuses_an_early_cpu_weight_producer(self):
        manager = object.__new__(GraphManager)
        manager.init_plan = BoundInitPlan(CONTRACT, Mock(), Mock())
        manager.mode, manager.archive, manager.capture_stream = 'load', Path('/archive'), object()
        manager.materialize_seconds = {}
        manager._restore_started = 0.0
        manager._start_restore_foundry = Mock(return_value=object())
        manager._finish_restore_foundry = Mock()
        weights = SimpleNamespace(start=Mock(), consume=Mock(), close=Mock(), metrics={}, started=True)
        foundry = SimpleNamespace(graph=SimpleNamespace())
        record = {'compatibility': {}, 'restore_init_plan': {}}
        with patch.dict(sys.modules, foundry=foundry), \
                patch('ember.graphs.graph_manager.validate_ember_archive_runtime', return_value=record), \
                patch('ember.graphs.restore_init.restore_initialization'):
            manager._materialize_pipeline({}, weights)
        weights.start.assert_not_called()
        weights.consume.assert_called_once()
        manager._finish_restore_foundry.assert_called_once()

    def test_load_joins_early_h2d_after_graph_handover(self):
        order = []
        manager = object.__new__(GraphManager)
        manager.init_plan = BoundInitPlan(CONTRACT, Mock(), Mock())
        manager.mode, manager.archive, manager.capture_stream = 'load', Path('/archive'), object()
        manager.materialize_seconds = {}
        manager._restore_started = 0.0
        manager._start_restore_foundry = lambda *args, **kwargs: object()
        manager._finish_restore_foundry = lambda pending: order.append('handover')
        manager.prime_eager = lambda: order.append('prime')
        manager.prime_after_restore = True
        weights = SimpleNamespace(started=True, transfer_thread=object(),
            finish_transfer=lambda: order.append('join-h2d'),
            consume=Mock(), close=Mock(), metrics={})
        foundry = SimpleNamespace(graph=SimpleNamespace())
        with patch.dict(sys.modules, foundry=foundry), \
                patch('ember.graphs.graph_manager.validate_ember_archive_runtime',
                      return_value={'compatibility': {}, 'restore_init_plan': {}}), \
                patch('ember.graphs.restore_init.restore_initialization'):
            manager._materialize_pipeline({}, weights)
        self.assertEqual(order, ['handover', 'prime', 'join-h2d'])
        weights.consume.assert_not_called()
        weights.close.assert_called_once()

    def test_foreign_init_plan_is_rejected_before_runtime_replay(self):
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            restore_initialization(dict(version=2, contract={'backend': 'foreign'}), CONTRACT)

    def test_second_backend_declares_its_own_contract_without_runtime_changes(self):
        import json
        other = InitContract('independent-backend', 7, (
            InitResource('handle', 'recreate'),
            InitResource('scratch', 'clear', ('handle',)),))
        ops = SimpleNamespace(get_current_alloc_offset=lambda: 0, native_record_begin=Mock(),
            init_record_end=Mock(return_value='{"events":[],"end_offset":64}'), init_record_replay=Mock())
        with patch('ember.graphs.restore_init.torch', SimpleNamespace(ops=SimpleNamespace(foundry=ops))):
            saved = json.loads(json.dumps(record_initialization(Mock(), other)))
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                restore_initialization(saved, CONTRACT)
            ops.init_record_replay.assert_not_called()
            restore_initialization(saved, other)
        ops.init_record_replay.assert_called_once()


if __name__ == '__main__':
    unittest.main()
