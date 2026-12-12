"""Coordinator preserves pipe order, handles faults and drains requests."""
from concurrent.futures import Future
from multiprocessing import Pipe
from pathlib import Path
import os
import queue
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

from ember.tp_engine import TensorParallelEngine
from ember.tp_contract import TPConfig
from ember.scheduler import Request, Scheduler, StepPlan


class CoordinatorFailureTests(unittest.TestCase):
    def setUp(self):
        self.engine = object.__new__(TensorParallelEngine)
        self.engine._kv_residency = None
        self.engine._pending_decode = None
        self.engine._decode_ticket = 0
        self.pairs = [Pipe() for _ in range(2)]
        self.engine._connections = [p[0] for p in self.pairs]
        self.engine._processes = [SimpleNamespace(poll=lambda: None) for _ in range(2)]
        self.engine.log_dir = Path("logs")

    def tearDown(self):
        for pair in self.pairs:
            for connection in pair:
                connection.close()

    def test_later_rank_failure_is_not_hidden_by_waiting_for_rank_zero(self):
        self.pairs[1][1].send({"rank": 1, "error": "communication registration failed"})
        with self.assertRaisesRegex(RuntimeError, "registration failed"):
            self.engine._receive_all(0.5)

    def test_residency_delta_precedes_execution_and_is_sent_once(self):
        from ember.kv_residency import KVResidencyTracker
        engine = self.engine
        engine.config = SimpleNamespace(timeout=1, ep_attention_dp=False)
        engine.scheduler = SimpleNamespace(has_work=True)
        tracker = engine._kv_residency = KVResidencyTracker(4)
        sent = []
        engine._send_all = sent.append
        engine._receive_all = lambda timeout: []
        tracker.retain(8)
        step = StepPlan(())
        engine._rpc('execute', plan=step)
        engine._rpc('execute', plan=step)
        tracker.drop(8)
        engine._rpc('kv_trim')
        self.assertEqual(sent, [
            {'op':'execute','plan':step,'kv_residency':{'commit':[2],'release':[]}},
            {'op':'execute','plan':step},
            {'op':'kv_trim','kv_residency':{'commit':[],'release':[2]}}])

    def test_memory_inspection_keeps_prefix_but_trim_releases_it(self):
        from unittest.mock import Mock
        engine = self.engine
        engine.scheduler = Scheduler(max_batch=2,max_context=16,block_size=4,num_blocks=8)
        engine.scheduler.prefix = Mock()
        engine._rpc = Mock(return_value='memory')
        inspection, trim = Future(), Future()
        engine._admit({'future':inspection,'op':'kv_memory'})
        engine.scheduler.prefix.clear.assert_not_called()
        engine._admit({'future':trim,'op':'kv_trim'})
        engine.scheduler.prefix.clear.assert_called_once()
        self.assertEqual(inspection.result(),'memory')
        self.assertEqual(trim.result(),'memory')

    def test_reply_order_comes_from_private_pipe(self):
        self.pairs[1][1].send({"samples": {}})
        self.pairs[0][1].send({"samples": {"request": 7}})
        replies = self.engine._receive_all(0.5)
        self.assertEqual(replies, [{"samples": {"request": 7}}, {"samples": {}}])

    def test_dead_worker_and_timeout_are_bounded(self):
        self.engine._processes[1] = SimpleNamespace(poll=lambda: 17)
        with self.assertRaisesRegex(RuntimeError, "rank 1 exited"):
            self.engine._receive_all(0.5)
        self.engine._processes[1] = SimpleNamespace(poll=lambda: None)
        with self.assertRaises(TimeoutError):
            self.engine._receive_all(0.03)

    def test_group_failure_completes_all_current_queued_and_control_futures(self):
        current, queued, control = Future(), Future(), Future()
        self.engine._lock = threading.Lock()
        self.engine._futures = {"active": current}
        self.engine._queue = queue.Queue()
        self.engine._queue.put([(None, queued, None, 0)])
        self.engine._queue.put({"future": control})
        self.engine._fail(RuntimeError("rank lost"))
        self.assertEqual(self.engine.state, "failed")
        for future in (current, queued, control):
            with self.assertRaisesRegex(RuntimeError, "rank lost"):
                future.result(timeout=0.1)

    def test_close_marker_drains_admitted_and_queued_requests(self):
        self._check_drain(profile=False)

    def test_idle_window_is_not_reentered_during_active_prefill_and_decode(self):
        self._check_drain(profile=False, chunk_size=1, admission_window_ms=4)
        self.assertEqual(self.engine._admission_stats['idle_batches'],1)

    def test_idle_admission_extends_only_for_large_burst(self):
        from unittest.mock import patch

        engine = self.engine
        engine.config = SimpleNamespace(admission_window_ms=5, max_batch=16,
                                        coalesce_prefill=False)
        admitted = []
        engine._admit = lambda items: admitted.append(len(items))

        class Replies:
            def __init__(self, values):
                self.values = iter(values)

            def get(self, timeout):
                value = next(self.values)
                if value is None:
                    raise queue.Empty
                return value

        engine._queue = Replies([None, [1] * 8])
        with patch('ember.tp_engine.time.monotonic', side_effect=[0, 0, .005, .006, .007]):
            self.assertFalse(engine._admit_idle([1] * 8))
        self.assertEqual(admitted, [8, 8])
        self.assertEqual(engine._admission_stats['max_batch'], 16)

        admitted.clear()
        engine._queue = Replies([None])
        with patch('ember.tp_engine.time.monotonic', side_effect=[0, 0, .005, .006]):
            self.assertFalse(engine._admit_idle([1] * 4))
        self.assertEqual(admitted, [4])

    def test_request_metrics_are_opt_in(self):
        self._check_drain(profile=True)

    def test_chunks_round_robin_and_decode_continue_while_draining(self):
        self._check_drain(profile=True, chunk_size=1)

    def _check_drain(self, profile, chunk_size=0, admission_window_ms=0):
        engine = self.engine
        engine.config = SimpleNamespace(timeout=1, prefill_chunk_size=chunk_size, decode_fastpath=False,
                                        ep_decode_relay=False, ep_attention_dp=False,
                                        prefill_decode_overlap=False,coalesce_prefill=False,prefill_token_relay=False,
                                        mixed_prefill_tokens=0,batch_token_budget=0,mixed_forward=False,prefill_graphs=False,mode='native',
                                        admission_window_ms=admission_window_ms,max_batch=2)
        engine._chunk_steps = 0
        engine._ep_owner = {}
        engine._chunk_last_request = None
        engine.profile = profile
        engine.scheduler = Scheduler(max_batch=2 if chunk_size else 1, max_context=8, block_size=4, num_blocks=3)
        engine.tokenizer = SimpleNamespace(decode=lambda tokens, **_: str(tokens))
        engine._queue = queue.Queue()
        engine._futures, engine._sinks, engine._requests, engine._planned = {}, {}, {}, {}
        engine.completed_metrics = []
        futures = [Future(), Future(), Future()]
        futures[0].cancel()
        engine._queue.put([(Request(str(i), (1, 2), 3), f, None, time.perf_counter())
                           for i, f in enumerate(futures)])
        engine._queue.put(None)
        operations = []
        chunks = []
        def rpc(op, **kwargs):
            operations.append(op)
            if op == 'prefill_batch':
                chunks.extend((c.request_id, c.start) for c in kwargs['chunks'])
                return [{'samples': {c.request_id: 7 for c in kwargs['chunks'] if c.sample}}]
            return [{"samples": {task.request_id: 7 for task in kwargs["plan"].tasks if task.sample}}] if op == "execute" else [{}]
        engine._rpc = rpc
        engine._send_all = lambda command: operations.append(command["op"])
        engine._receive_all = lambda timeout: [{"state": "closed"}]
        engine._stop_workers = lambda: None
        engine._work()
        self.assertEqual(engine.state, "closed")
        self.assertTrue(futures[0].cancelled())
        for future in futures[1:]:
            self.assertEqual(future.result(timeout=0.1)["token_ids"], [7, 7, 7])
        self.assertEqual(operations[-2:], ["stats", "close"])
        engine.scheduler.prefix.clear()
        self.assertEqual(engine.scheduler.blocks.free_count, 2)
        self.assertEqual(len(engine.completed_metrics), 2 if profile else 0)
        self.assertEqual(engine._requests, {})
        if profile and chunk_size:
            report = engine._scheduling_profile.report()
            self.assertGreater(report['iterations'], 0)
            self.assertEqual(report['prefill_rows'], 4)
            self.assertEqual(report['graph_eligible_prefill_rows'], 0)
        if not profile:
            self.assertFalse(hasattr(engine, '_scheduling_profile'))
        if chunk_size:
            self.assertEqual(chunks, [('1', 0), ('2', 0), ('1', 1), ('2', 1)])
            self.assertEqual(engine._chunk_steps, 4)
            self.assertEqual(operations[:3], ['prefill_batch', 'prefill_batch', 'execute'])


class BootstrapTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "worker descriptors and parent-death supervision require Linux")
    def test_actual_workers_bootstrap_without_tcp_or_cuda(self):
        # Suppress only the configuration send: real child workers announce
        # themselves over inherited descriptors, then wait before importing torch.
        for _ in range(3):
            with tempfile.TemporaryDirectory() as directory:
                engine = object.__new__(TensorParallelEngine)
                engine.config = TPConfig("unused", world_size=4, timeout=10)
                engine._temporary = SimpleNamespace(name=directory)
                engine.log_dir = Path(directory)
                engine.devices = ('0', '1', '2', '3')
                engine._processes, engine._connections, engine._logs = [], [], []
                engine.identity = {}
                sent = []
                engine._send_all = sent.append
                try:
                    engine._start_workers()
                    self.assertEqual(len(sent), 1)
                    self.assertEqual(len(engine._connections), 4)
                    self.assertTrue(all(p.poll() is None for p in engine._processes))
                finally:
                    engine._stop_workers()
                self.assertTrue(all(p.poll() is not None for p in engine._processes))


if __name__ == "__main__":
    unittest.main()
