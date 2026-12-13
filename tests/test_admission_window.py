"""Idle coalescing deadlines, queue ordering and tokenized stream submission."""
from concurrent.futures import CancelledError, Future
from dataclasses import replace
import queue
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine


class AdmissionWindowTests(unittest.TestCase):
    def engine(self, window=4, target=4):
        e=object.__new__(DistributedEngine)
        e.config=ParallelConfig('unused',max_batch=target,admission_window_ms=window)
        e._queue=queue.Queue();e._admit=Mock()
        return e

    def test_partial_local_ep_burst_gets_one_extension(self):
        from tests.test_execution_manifest import ep
        e = self.engine()
        e.config = replace(ep()[0], attention='flashinfer', admission_window_ms=5)
        self.assertTrue(e.config.schedule.local_prefill)
        e._queue.put([2] * 10)
        with patch('ember.distributed.engine.time.monotonic', side_effect=[0, .005, .006, .009]):
            self.assertFalse(e._admit_idle([1] * 6))
        self.assertEqual(e._admission_stats['max_batch'], 16)
        with patch('ember.distributed.engine.time.monotonic', side_effect=[0, .005, .006]):
            self.assertFalse(e._admit_idle([1]))
        with patch('ember.distributed.engine.time.monotonic', side_effect=[0, .005, .010, .011]):
            self.assertFalse(e._admit_idle([1] * 6))

    def test_capacity_ends_window_without_waiting_for_deadline(self):
        e=self.engine();e._queue.put([2,3]);e._queue.put([4]);e._queue.put([5])
        with patch('ember.distributed.engine.time.monotonic',return_value=0):
            self.assertFalse(e._admit_idle([1]))
        self.assertEqual([c.args[0] for c in e._admit.call_args_list],[[1],[2,3],[4]])
        self.assertEqual(e._queue.get_nowait(),[5])
        self.assertEqual(e._admission_stats['max_batch'],4)

    def test_deadline_is_not_extended_by_arrivals(self):
        e=self.engine();now=[0.0];timeouts=[]
        def receive(timeout):
            timeouts.append(timeout)
            if len(timeouts)==1:
                now[0]=.003;return [2]
            now[0]+=timeout;raise queue.Empty
        e._queue=SimpleNamespace(get=receive)
        with patch('ember.distributed.engine.time.monotonic',side_effect=lambda:now[0]):
            e._admit_idle([1])
        self.assertAlmostEqual(timeouts[0],.004)
        self.assertAlmostEqual(timeouts[1],.001)
        self.assertAlmostEqual(e._admission_stats['window_seconds'],.004)

    def test_disabled_single_slot_and_diagnostics_do_not_wait(self):
        for e,items in ((self.engine(window=0),[1]),(self.engine(target=1),[1]),
                        (self.engine(),{'op':'validate'})):
            e._queue.get=Mock(side_effect=AssertionError('must not wait'))
            self.assertFalse(e._admit_idle(items))

    def test_close_and_control_preserve_queue_order(self):
        e=self.engine();e._queue.put(None);e._queue.put([2])
        self.assertTrue(e._admit_idle([1]));self.assertEqual(e._queue.get_nowait(),[2])
        e=self.engine();control={'op':'validate'};e._queue.put(control);e._queue.put([2])
        self.assertFalse(e._admit_idle([1]))
        self.assertEqual([c.args[0] for c in e._admit.call_args_list],[[1],control])
        self.assertEqual(e._queue.get_nowait(),[2])

    def test_setting_is_runtime_only_and_rejects_unbounded_waits(self):
        base=ParallelConfig('unused')
        self.assertEqual(base.compatibility(),replace(base,admission_window_ms=4).compatibility())
        for invalid in (-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):replace(base,admission_window_ms=invalid)

    def token_engine(self):
        e=object.__new__(DistributedEngine)
        e.tokenizer=SimpleNamespace(encode=Mock(return_value=[1,2]),eos_token_id=7)
        e.stop_tokens=SimpleNamespace(resolve=lambda eos:(eos,))
        e._queue=queue.Queue();e._lock=threading.Lock()
        e._closing=e.profile=False;e._failure=None;e.state='ready'
        return e

    def test_stream_preserves_upstream_arrival(self):
        engine = self.token_engine()
        for ids in (None, [1, 2]):
            engine.generate_stream('prompt', 2, prompt_token_ids=ids, arrival_ns=123)
            request, future, _, _ = engine._queue.get_nowait()[0]
            self.assertEqual(request.arrival_ns, 123)
            future.cancel()

    def test_tokenized_stream_reuses_ids_and_freezes_eos(self):
        e=self.token_engine();ids=[1,2]
        stream=e.generate_stream('prompt',2,prompt_token_ids=ids)
        request,future,sink,_=e._queue.get_nowait()[0]
        ids.append(8);e.tokenizer.eos_token_id=None
        self.assertEqual(request.prompt_tokens,(1,2));self.assertEqual(request.eos_token_ids,(7,))
        e.tokenizer.encode.assert_not_called()
        sink.put((3,));sink.put((3,7));future.set_result({})
        self.assertEqual(list(stream),[[3],[3,7]])

    def test_text_and_token_paths_share_queue_and_propagate_failure(self):
        e=self.token_engine();e.submit_many(['a','b'])
        self.assertEqual(e.tokenizer.encode.call_count,2)
        self.assertEqual([i[0].prompt_tokens for i in e._queue.get_nowait()],[(1,2),(1,2)])
        for cancel in (False,True):
            stream=e.generate_stream('p',prompt_token_ids=[1])
            _,future,_,_=e._queue.get_nowait()[0]
            if cancel:future.cancel()
            else:future.set_exception(RuntimeError('worker'))
            with self.assertRaises(CancelledError if cancel else RuntimeError):list(stream)


if __name__=='__main__':unittest.main()
