"""Exercise enqueue receipts against delayed execution, COW, reuse and failure."""
from concurrent.futures import Future
import queue
import unittest
from types import SimpleNamespace

from ember.scheduling.scheduler import Request, Scheduler
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine
from ember.distributed.worker_pipeline import WorkerPipeline


class DelayedEvent:
    def __init__(self):
        self.action = lambda: None
        self.waits = 0

    def record(self, stream):
        self.action = stream

    def synchronize(self):
        self.waits += 1
        self.action()
        self.action = lambda: None


class WorkerPipelineTests(unittest.TestCase):
    def test_receipt_does_not_complete_work_and_next_boundary_drains_once(self):
        event, actions = DelayedEvent(), []
        gate = WorkerPipeline(event)
        gate.submit(lambda: actions.append('gpu'))
        actions.append('cpu-next-plan')
        self.assertEqual(actions, ['cpu-next-plan'])
        gate.drain()
        actions.append('unmap-or-overwrite')
        gate.drain()
        self.assertEqual(actions, ['cpu-next-plan', 'gpu', 'unmap-or-overwrite'])
        self.assertEqual((gate.submissions, gate.fences, event.waits), (1, 1, 1))

    def test_failed_completion_never_opens_the_reuse_boundary(self):
        def failure():
            raise RuntimeError('device failure')
        gate = WorkerPipeline(DelayedEvent())
        gate.submit(failure)
        with self.assertRaisesRegex(RuntimeError, 'device failure'):
            gate.drain()
        self.assertTrue(gate.pending)
        self.assertEqual(gate.fences, 0)

    def test_prefill_pipeline_has_no_configuration_switch(self):
        self.assertNotIn('overlap_schedule', ParallelConfig('unused').compatibility())
        with self.assertRaises(TypeError):
            ParallelConfig('unused', overlap_schedule=False)

    def run_engine(self, overlap, *, fail=False, blocks=9, repeated=True, track_releases=False):
        engine = object.__new__(DistributedEngine)
        engine.config = ParallelConfig('unused', max_batch=2, max_context=24,
                                 prefill_chunk_size=3)
        engine.scheduler = Scheduler(max_batch=2, max_context=24, block_size=4, num_blocks=blocks)
        engine._slots = None
        engine._kv_residency = None
        engine._pending_decode = None
        engine._decode_ticket = 0
        release = []
        if track_releases:
            engine._kv_residency = SimpleNamespace(take=lambda: release.pop() if release else None,
                                                   reserve=lambda groups: None)
            publish = engine._publish
            def publish_then_release(sampled, completed):
                publish(sampled, completed)
                if completed:
                    release.append({'commit': [], 'release': [9]})
            engine._publish = publish_then_release
        engine._queue = queue.Queue()
        engine._futures, engine._sinks, engine._requests, engine._planned = {}, {}, {}, {}
        engine._chunk_steps, engine.profile = 0, False
        engine._lock = __import__('threading').Lock()
        engine.tokenizer = SimpleNamespace(decode=lambda tokens, **kw: str(tokens))
        event = DelayedEvent()
        gate = WorkerPipeline(event)
        futures = [Future() for _ in range(4)]
        futures[-1].cancel()
        requests = [Request(str(i), tuple(range(1, 10)) if repeated else
                            tuple(range(1+i*20, 10+i*20)), 5, eos_token_id=44) for i in range(4)]
        engine._queue.put([(r, f, None, 0) for r, f in zip(requests, futures)])
        engine._queue.put(None)
        memory, traces, pending_plans, operations = {}, [], [], []

        original_plan = engine.scheduler.plan_iteration
        def plan(**kw):
            pending_plans.append(gate.pending)
            return original_plan(**kw)
        engine.scheduler.plan_iteration = plan

        def rpc(op, **kw):
            operations.append(op)
            # Same boundary as the production worker: drain before KV mutation
            # or backend execution, even after the logical scheduler advanced.
            gate.drain()
            if op not in ('execute', 'prefill_batch'):
                return [{}]
            chunks = kw.get('chunks', ())
            tasks = kw['plan'].tasks if op == 'execute' else ()
            copies = kw['plan'].copies if op == 'execute' else kw['copies']
            traces.append((op, chunks or tasks, copies))
            histories = {r.request_id: r.prompt_tokens + tuple(r.generated) for r in requests}
            def execute():
                if fail:
                    raise RuntimeError('delayed GPU failure')
                for copy in copies:
                    for i in range(copy.tokens):
                        memory[copy.destination*4+i] = memory[copy.source*4+i]
                for chunk in chunks:
                    self.assertEqual(tuple(memory[s] for s in chunk.past_slots),
                                     histories[chunk.request_id][:chunk.start])
                    memory.update(zip(chunk.write_slots, chunk.token_ids))
                for task in tasks:
                    self.assertEqual(tuple(memory[s] for s in task.context_slots[:-1]),
                                     histories[task.request_id][:task.position])
                    memory[task.write_slot] = task.token_id
            deferred = overlap and op == 'prefill_batch' and not any(c.sample for c in chunks)
            if deferred:
                gate.submit(execute)
            else:
                execute()
            selected = chunks or tasks
            samples = {t.request_id: 42 + len(engine.scheduler.get(t.request_id).generated)
                       for t in selected if t.sample}
            return [{'samples': samples, 'queued': deferred}]
        engine._rpc = rpc
        engine._send_all = lambda command: gate.drain()
        engine._receive_all = lambda timeout: [{}]
        engine._stop_workers = lambda: None
        engine._work()
        self.assertTrue(futures[-1].cancelled())
        if fail:
            for f in futures[:-1]:
                with self.assertRaisesRegex(RuntimeError, 'delayed GPU failure'):
                    f.result()
            self.assertEqual(engine.state, 'failed')
            return
        self.assertEqual(engine.state, 'closed')
        if track_releases:
            self.assertEqual(operations[-2:], ['kv_residency', 'stats'])
            self.assertEqual(release, [])
        self.assertFalse(gate.pending)
        self.assertEqual(gate.submissions, gate.fences)
        if overlap:
            self.assertTrue(any(pending_plans), 'scheduler must run before GPU completion')
        engine.scheduler.prefix.clear()
        self.assertEqual(engine.scheduler.blocks.free_count, blocks-1)
        return ([f.result()['token_ids'] for f in futures[:-1]], traces,
                engine.scheduler.cow_copies, engine.scheduler.preemptions)

    def test_delayed_prefill_preserves_schedule_prefix_cow_and_outputs(self):
        baseline = self.run_engine(False)
        candidate = self.run_engine(True)
        self.assertEqual(candidate, baseline)
        self.assertGreater(candidate[2], 0)

    def test_pressure_reuse_and_distinct_prompts_preserve_execution(self):
        self.assertEqual(self.run_engine(True, blocks=6, repeated=False),
                         self.run_engine(False, blocks=6, repeated=False))

    def test_async_failure_fails_requests_instead_of_publishing_success(self):
        self.run_engine(True, fail=True)

    def test_final_sampling_flushes_releases_before_engine_becomes_idle(self):
        self.run_engine(True, track_releases=True)


if __name__ == '__main__':
    unittest.main()
