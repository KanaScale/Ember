"""Run from the repository root with python -B -m unittest discover -s docs/research/init_effects."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import MagicMock, patch

from effects import Step, build, evaluate, segments, solve, timing

SAMPLE = json.loads(Path(__file__).with_name('sample.json').read_text())
META = SAMPLE['meta']


class EffectsTests(unittest.TestCase):
    def test_alias_coverage(self):
        s = segments(META['views'])
        self.assertEqual(s['storage:tp:buffer'], s['tp:buffer'] + s['tp:gather'])
        self.assertFalse(set(s['tp:buffer']) & set(s['tp:gather']))

    def test_plan(self):
        plans = evaluate(SAMPLE)['plans']
        base = plans['observed_path_model']
        self.assertEqual(base['kept'], ['plan.bind'])
        self.assertEqual(base['omitted_bytes'], (72 << 20) + 8192)
        self.assertEqual(plans['gather_dirty_before']['kept'], ['pre.tp:gather', 'plan.bind'])
        self.assertEqual(plans['buffer_dirty_between']['kept'], ['post.tp:buffer', 'plan.bind'])
        self.assertFalse(plans['dirty_all']['omitted'])
        self.assertEqual(plans['backend_already_bound']['kept'], [])

    def test_all_dirty_subsets(self):
        # Independent oracle: invalidate one or more of the five unique writes
        # in each interval. A write to one subview must not dirty its neighbour.
        names = ['kv:padding', 'tp:buffer', 'tp:gather']
        for mask in range(32):
            before = [name for i, name in enumerate(names) if mask & (1 << i)]
            after = [name for i, name in enumerate(names[1:], 3) if mask & (1 << i)]
            want = ['pre.' + name for name in before] + ['post.' + name for name in after]
            with self.subTest(mask=mask):
                plan = solve(build(META, before=before, between=after))
                self.assertEqual(plan['kept'], want + ['plan.bind'])

    def test_warmup_dependency(self):
        with self.assertRaisesRegex(ValueError, 'WorkerPreparation'):
            solve(build(META, minimal_plan=False))
        self.assertEqual(solve(build(dict(META, worker_prepare=False)))['kept'], [])
        with self.assertRaisesRegex(ValueError, 'graph.bind'):
            solve(build(dict(META, cursor=META['cursor'] + (20 << 20))))

    def test_barrier_and_protocol_survive(self):
        steps = build(META)
        for name in ('pre.drain+peer_barrier', 'post.drain+peer_barrier',
                     'pre.lamport+flags+sync', 'post.lamport+flags+sync',
                     'pre.stream_sync+peer_barrier', 'post.stream_sync+peer_barrier'):
            self.assertEqual(sum(s.name == name and not s.optional for s in steps), 1)

    def test_provider_choice_is_not_greedy(self):
        # A small producer for each effect can cost more than one joint producer.
        trace = [Step('joint', writes=(('x', 1), ('y', 1)), optional=True, nbytes=5),
                 Step('x', writes=(('x', 1),), optional=True, nbytes=3),
                 Step('y', writes=(('y', 1),), optional=True, nbytes=3),
                 Step('consumer', (('x', 1), ('y', 1)))]
        self.assertEqual(solve(trace)['kept'], ['joint'])
        trace[-1] = Step('consumer', (('x', 1),))
        self.assertEqual(solve(trace)['kept'], ['x'])

    def test_crossover(self):
        rows = [dict(reset=.050, handover=2, data_ready=1.5),
                dict(reset=.001, handover=1.999, data_ready=1.98)]
        self.assertEqual(timing(rows)['join_shift_ms'], 2)
        rows[0]['data_ready'] = 2.1
        self.assertEqual(timing(rows)['join_shift_ms'], 0)

    def test_actual_callbacks(self):
        # Execute Ember's real LOAD branches with CPU spies at library boundaries.
        # Drain operations are observed, not executed. Device independence is NOT tested.
        torch, foundry = MagicMock(), MagicMock()
        modules = {'torch': torch, 'torch.distributed': torch.distributed,
                   'torch.distributed._symmetric_memory': torch.distributed._symmetric_memory,
                   'foundry': foundry}
        with patch.dict(sys.modules, modules), patch.dict('os.environ', {'EMBER_NONFUSED_INIT_PLAN': '1'}):
            from ember.distributed.collective import Collective
            from ember.distributed.worker_runtime import WorkerRuntime
            from ember.execution.execution_backend import bind_initialization
            from ember.graphs.graph_manager import GraphManager
            from ember.distributed import worker_preparation
            calls = []
            def mark(name):
                return lambda *args, **kwargs: calls.append(name)
            sys.modules['ember.models.exact_cute_norm'] = Obj(prefill_norm_artifacts=mark('norm.bind'))
            sys.modules['ember.execution.flashinfer_aot'] = Obj(stage_libraries=None, verify_libraries=mark('libraries'))
            torch.cuda.synchronize.side_effect = mark('drain')
            torch.distributed.barrier.side_effect = mark('peer')
            foundry.preallocate_cublas_workspaces.side_effect = mark('prepare')
            torch.ops.foundry.init_record_replay.side_effect = mark('replay')
            coll = Obj(stream=Obj(synchronize=mark('stream')), group='main',
                       buffer=Obj(zero_=mark('buffer')), gather_buffer=Obj(zero_=mark('gather')),
                       push=None, reduce_norm=Obj(reset=mark('protocol')))
            coll.reset_for_restore = lambda: Collective.reset_for_restore(coll)
            cfg = Obj(world_size=4, attention_tp_size=4, mode='load', dtype='bfloat16',
                      attention='flashinfer', decode_fastpath=True, decode_fusion=False,
                      decode_reduce_norm=True, uses_init_plan=True, fa3_fence=False,
                      guard_decode_cost=False, mixed_backbone=None)
            init = bind_initialization(cfg, Obj(zero=mark('kv')), coll, prefill_init=True)
            record = dict(compatibility={}, restore_init_plan=dict(
                version=2, contract=init.contract.identity(), memory={}))
            graphs = Obj(init_plan=init, capture_stream=coll.stream, mode='load',
                         materialize_seconds={}, execution=Obj(weights_bound=True),
                         defer_weights=False, join_prefill=None, prime_after_restore=False,
                         prime_eager=True, _prime_eager=mark('prime'),
                         _start_restore_foundry=mark('submit'), _restore_started=0,
                         _finish_restore_foundry=mark('handover'))
            graphs.materialize = lambda *a, **kw: GraphManager._materialize_pipeline(graphs, {}, None, record=record)
            worker = Obj(config=cfg, graphs=graphs, collective=coll, audit=False, stages={'flashinfer_aot': {}},
                         compatibility={}, started=0, weights=Obj(metrics={}), trace=None, model=None, rank_archive='.',
                         cache=Obj(groups=()), execution=Obj(live_kv={}), mla_bundle=False,
                         startup=Obj(artifacts=Obj(standalone_norm=False)), prefill_aot=True,
                         layers=None, flashinfer_aot=True, weight_threads=0, weight_index=None,
                         packed_weights=False, deferred=False)
            with ExitStack() as cleanup:
                WorkerRuntime._materialize(worker, cleanup)
            reset = ['drain', 'peer', 'buffer', 'gather', 'protocol', 'stream', 'peer']
            self.assertEqual(calls, ['prepare', 'replay', 'kv'] + reset +
                             ['submit', 'prime', 'handover', 'norm.bind', 'libraries'] + reset)
            torch.cuda.get_device_capability.return_value = (9, 0)
            wrapper = Obj(_backend=None)
            prefill = Obj(attention=Obj(wrapper=wrapper), graphs=Obj(mixed_pair=[Obj(attention=None)]))
            with patch.object(worker_preparation, 'qualified_backend_files', return_value=True):
                with self.assertRaisesRegex(ValueError, 'audited'):
                    worker_preparation.WorkerPreparation(prefill, graphs)
                wrapper._backend = 'fa2'
                worker_preparation.WorkerPreparation(prefill, graphs)
