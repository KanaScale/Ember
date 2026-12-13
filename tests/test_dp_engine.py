import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from concurrent.futures import Future

from ember.distributed.dp_engine import DataParallelEngine
from ember.distributed.config import ParallelConfig
from ember.distributed.layout import GroupLayout


class Replica:
    created = []

    def __init__(self, config, *, devices, cpu_plan, log_dir, profile, tokenizer_class_future):
        self.config, self.devices, self.cpu_plan = config, devices, cpu_plan
        model_type = 'qwen3_moe' if config.ep_fused_moe else 'qwen3'
        self.layout = GroupLayout.resolve(config, model_type)
        self.state = 'ready'
        self.futures = []
        self.closed = False
        self.created.append(self)
        if config.mode == 'save':
            archive = Path(config.archive)
            archive.mkdir()
            (archive / 'complete.json').write_text(json.dumps({'devices': devices}))

    def submit_many(self, prompts, count, *, stream_sinks):
        future = Future()
        self.futures.append((prompts, stream_sinks, future))
        return [future]

    submit_token_ids = submit_many

    def execution_stats(self):
        return {'devices': self.devices}

    def profile_report(self):
        return {'devices': self.devices}

    def close(self):
        self.closed = True


class DataParallelEngineTests(unittest.TestCase):
    def setUp(self):
        Replica.created = []
        self.tokenizer_import = patch('ember.distributed.dp_engine._tokenizer_class', return_value=object())
        self.tokenizer_import.start()
        self.addCleanup(self.tokenizer_import.stop)

    def test_replica_device_mapping_and_least_pending_routing(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='4,5,6,7'), \
                patch('ember.distributed.dp_engine.DistributedEngine', Replica):
            engine = DataParallelEngine(ParallelConfig('model', world_size=2, worker_cpu_affinity=False), 2)
            self.assertTrue(all(thread.is_alive() for thread in engine._init_pool._threads))
            self.assertEqual(engine.device_groups, (('4', '5'), ('6', '7')))
            futures = engine.submit_many(['a', 'b', 'c', 'd'])
            self.assertEqual([len(replica.futures) for replica in Replica.created], [2, 2])
            self.assertEqual(engine.execution_stats()['pending'], [2, 2])
            futures[0].set_result({'text': 'a'})
            self.assertEqual(engine.execution_stats()['pending'], [1, 2])
            engine.submit_many(['e'])
            self.assertEqual(engine.execution_stats()['pending'], [2, 2])
            engine.close()
            self.assertTrue(all(not thread.is_alive() for thread in engine._init_pool._threads))
            self.assertTrue(all(replica.closed for replica in Replica.created))

    def test_save_load_archive_identity_and_replica_membership(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, CUDA_VISIBLE_DEVICES='4,5'), \
                patch('ember.distributed.dp_engine.DistributedEngine', Replica), \
                patch('ember.distributed.dp_engine.model_identity', return_value={'name': 'model'}):
            root = Path(temp) / 'dp'
            save = DataParallelEngine(ParallelConfig('model', world_size=1, mode='save', worker_cpu_affinity=False,
                                               archive=str(root)), 2)
            self.assertTrue((root / 'complete.json').is_file())
            save.close()
            load = DataParallelEngine(ParallelConfig('model', world_size=1, mode='load', worker_cpu_affinity=False,
                                               archive=str(root)), 2)
            self.assertEqual(load.state, 'ready')
            load.close()
            (root / 'dp_1' / 'complete.json').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'DP archive does not match'):
                DataParallelEngine(ParallelConfig('model', world_size=1, mode='load', worker_cpu_affinity=False,
                                            archive=str(root)), 2)

    def test_rejects_duplicate_or_unallocated_devices(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='4,5'):
            config = ParallelConfig('model', world_size=1, worker_cpu_affinity=False)
            for devices in (('4', '4'), ('4', '6'), ('4',)):
                with self.assertRaisesRegex(ValueError, 'distinct allocated'):
                    DataParallelEngine(config, 2, devices=devices)

    def test_global_cpu_plan_is_partitioned_across_replicas(self):
        plan = {'rank_cpus': [21, 22], 'gpu_numa_nodes': [0, 0], 'bound': True}
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='4,5'), \
                patch('ember.distributed.dp_engine.DistributedEngine', Replica), \
                patch('ember.distributed.worker_affinity.plan_worker_cpus', return_value=plan) as planner:
            engine = DataParallelEngine(ParallelConfig('model', world_size=1), 2)
            planner.assert_called_once_with(('4', '5'))
            self.assertEqual([replica.cpu_plan['rank_cpus'] for replica in Replica.created],
                             [[21], [22]])
            engine.close()

    def test_streaming_preserves_replica_output(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='4,5'), \
                patch('ember.distributed.dp_engine.DistributedEngine', Replica):
            engine = DataParallelEngine(ParallelConfig('model', world_size=1,
                                                 worker_cpu_affinity=False), 2)
            events = engine.generate_stream('hello', 3)
            _, sinks, future = Replica.created[0].futures[0]
            sinks[0].put((7, 8))
            future.set_result({'text': 'done'})
            self.assertEqual(list(events), [[7, 8]])
            self.assertEqual(engine.execution_stats()['pending'], [0, 0])
            engine.close()

    def test_dp_ep_preserves_replica_rank_spaces(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7'), \
                patch('ember.distributed.dp_engine.DistributedEngine', Replica):
            config = ParallelConfig('model', world_size=4, attention_tp_size=1,
                                    ep_attention_dp=True, ep_fused_moe=True, worker_cpu_affinity=False)
            engine = DataParallelEngine(config, 2)
            self.addCleanup(engine.close)
            stats = engine.execution_stats()
            self.assertEqual(stats['device_groups'], (('0', '1', '2', '3'), ('4', '5', '6', '7')))
            self.assertEqual([stats[key] for key in ('dp_size', 'tp_size', 'ep_size',
                'group_size', 'attention_dp_size')], [2, 1, 4, 4, 4])

    def test_cli_routes_dp_to_native_engine(self):
        from ember.cli import main
        with patch('ember.distributed.dp_engine.DataParallelEngine') as factory, \
                patch('builtins.print') as output:
            factory.return_value.generate.return_value = {'text': 'ok', 'token_ids': [1]}
            main(['--model', 'model', '--dp-size', '2', '--prompt', 'hello'])
            self.assertEqual(factory.call_args.args[1], 2)
            self.assertEqual(factory.call_args.args[0].world_size, 1)
            factory.return_value.close.assert_called_once()
            self.assertIn('ok', output.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
