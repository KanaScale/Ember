"""Ordered decode futures under EOS, batch changes, page pressure and errors."""
from concurrent.futures import Future
from pathlib import Path
import queue
import threading
from types import SimpleNamespace
import unittest

from ember.scheduling.scheduler import DeviceToken, Request, Scheduler, StepPlan, TokenTask
from ember.scheduling.token_relay import token_segments, TokenRelay
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine
from ember.distributed.worker_pipeline import WorkerPipeline
from tests.test_worker_pipeline import DelayedEvent


class DecodeRelayTests(unittest.TestCase):
    def run_engine(self, async_decode, *, eos=None, blocks=12, fail=False, repeated=True, chunk=3, joint=False, prefill_relay=False, max_new=5, mixed_budget=0, mixed=False):
        engine = object.__new__(DistributedEngine)
        engine.config = ParallelConfig('unused', max_batch=2, max_context=32,
                                 decode_fastpath=async_decode, prefill_chunk_size=chunk,
                                 world_size=4 if joint else 2, operator_resources=joint,
                                 prefill_decode_overlap=joint,prefill_token_relay=prefill_relay,
                                 mixed_prefill_tokens=mixed_budget, mixed_forward=mixed)
        engine.scheduler = Scheduler(max_batch=2, max_context=32, block_size=4, num_blocks=blocks)
        engine._kv_residency, engine._pending_decode, engine._decode_ticket = None, None, 0
        engine._slots = None
        engine._queue, engine._lock = queue.Queue(), threading.Lock()
        engine._futures, engine._sinks, engine._requests, engine._planned = {}, {}, {}, {}
        engine._chunk_steps, engine.profile = 0, False
        engine._stop_workers = lambda: None
        engine.tokenizer = SimpleNamespace(decode=lambda tokens, **kw: str(tokens))
        engine.log_dir = Path('unused')
        requests = [Request(str(i), tuple(range(1, 10)) if repeated else tuple(range(1+i*20, 10+i*20)),
                            max_new, eos_token_id=eos) for i in range(4)]
        futures, sinks = [Future() for _ in requests], [queue.SimpleQueue() for _ in requests]
        engine._queue.put([(r, f, sink, 0) for r, f, sink in zip(requests, futures, sinks)])
        engine._queue.put(None)
        gate = WorkerPipeline(DelayedEvent())
        memory, bank, produced, reply = {}, {}, {}, {}
        truth = {r.request_id: list(r.prompt_tokens) for r in requests}
        planned_pending, device_reads = [], []
        original = engine.scheduler.plan_iteration
        def plan(**kw):
            planned_pending.append(engine._pending_decode is not None and gate.pending)
            return original(**kw)
        engine.scheduler.plan_iteration = plan

        mixed_commands = []
        def send(command):
            nonlocal reply, produced
            gate.drain()
            completed, produced = produced, {}
            op = command['op']
            reply = {'completed': completed}
            if op not in ('execute', 'prefill_batch'):
                return
            plan = command.get('decode_plan', command.get('plan', StepPlan(())))
            chunks = command.get('chunks', ())
            mixed_plan = command.get('mixed_decode')
            if mixed_plan is not None:
                mixed_commands.append(command)
                self.assertNotIn('decode_plan', command)
                self.assertEqual([c.request_id for c in chunks[:len(mixed_plan.tasks)]],
                                 [t.request_id for t in mixed_plan.tasks])
                plan = mixed_plan
                chunks = chunks[len(plan.tasks):]
            copies = plan.copies if op == 'execute' else command['copies']
            ticket = command.get('ticket')
            prefill_ticket = command.get('prefill_ticket')
            deferred = (not any(c.sample for c in chunks) if 'decode_plan' in command else
                        ticket is not None or op == 'prefill_batch' and not any(c.sample for c in chunks))
            deferred = deferred or prefill_ticket is not None
            def execute():
                nonlocal produced
                if fail and (ticket is not None or prefill_ticket is not None):
                    raise RuntimeError('async decode failure')
                for copy in copies:
                    for i in range(copy.tokens):
                        memory[copy.destination*4+i] = memory[copy.source*4+i]
                samples = {}
                for c in chunks:
                    self.assertEqual([memory[s] for s in c.past_slots], truth[c.request_id][:c.start])
                    memory.update(zip(c.write_slots, c.token_ids))
                    if c.sample:
                        samples[c.request_id] = c.token_ids[-1]+1
                        truth[c.request_id].append(samples[c.request_id])
                for row, t in enumerate(plan.tasks):
                    token = bank[t.token_id.slot] if isinstance(t.token_id, DeviceToken) else t.token_id
                    if isinstance(t.token_id, DeviceToken):
                        device_reads.append(t.request_id)
                    self.assertEqual([memory[s] for s in t.context_slots[:-1]], truth[t.request_id][:t.position])
                    self.assertEqual(token, truth[t.request_id][t.position])
                    memory[t.write_slot] = token
                    if t.sample:
                        samples[t.request_id] = token+1
                        truth[t.request_id].append(token+1)
                    if ticket is not None:
                        bank[(ticket % 2)*engine.config.max_batch+row] = samples[t.request_id]
                if prefill_ticket is not None:
                    for row,c in enumerate(c for c in chunks if c.sample):
                        offset = len(plan.tasks) if ticket is not None else 0
                        bank[(prefill_ticket % 2)*engine.config.max_batch+offset+row] = samples[c.request_id]
                if ticket is not None or prefill_ticket is not None:
                    produced = samples
                if ticket is None or not deferred:
                    reply['samples'] = samples
            if deferred:
                reply.update(queued=True, samples={})
                gate.submit(execute)
            else:
                execute()
                reply['queued'] = ticket is not None
        engine._send_all = send
        engine._receive_all = lambda timeout: [dict(reply), dict(reply)]
        engine._work()
        if fail:
            self.assertEqual(engine.state, 'failed')
            for future in futures:
                with self.assertRaisesRegex(RuntimeError, 'async decode failure'):
                    future.result()
            return
        self.assertEqual(engine.state, 'closed')
        if mixed:
            self.assertTrue(mixed_commands)
        self.assertIsNone(engine._pending_decode)
        self.assertFalse(gate.pending)
        results = [f.result()['token_ids'] for f in futures]
        for r, tokens, sink in zip(requests, results, sinks):
            expected = list(range(r.prompt_tokens[-1]+1, r.prompt_tokens[-1]+max_new+1))
            if eos in expected:
                expected = expected[:expected.index(eos)+1]
            self.assertEqual(tokens, expected)
            seen = []
            while not sink.empty():
                value = sink.get()
                self.assertTrue(all(isinstance(v, int) for v in value))
                seen.append(value)
            self.assertEqual(seen, [tuple(expected[:i]) for i in range(1, len(expected)+1)])
        engine.scheduler.prefix.clear()
        self.assertEqual(engine.scheduler.blocks.free_count, blocks-1)
        if async_decode and chunk and max_new > 1 and (prefill_relay or any(len(v)>1 for v in results)):
            self.assertTrue(any(planned_pending))
            self.assertGreater(len(device_reads), 0)
        return results

    def test_device_tokens_and_cpu_planning_overlap_without_extra_max_length_tokens(self):
        self.assertEqual(self.run_engine(True), self.run_engine(False))

    def test_joint_commands_preserve_device_tokens_and_eos(self):
        for eos in (None, 12):
            self.assertEqual(self.run_engine(True, joint=True, eos=eos), self.run_engine(True, eos=eos))

    def test_mixed_budget_with_joint_relay_eos_and_pressure(self):
        for budget in (1, 5):
            for eos in (None, 10, 12):
                options = dict(joint=True, prefill_relay=True, eos=eos, blocks=6, repeated=False)
                self.assertEqual(self.run_engine(True, mixed_budget=budget, **options),
                                 self.run_engine(True, **options))

    def test_unified_mixed_forward_relay_eos_and_pressure(self):
        for eos in (None, 10, 12):
            options = dict(joint=True, prefill_relay=True, eos=eos, blocks=6, repeated=False)
            self.assertEqual(self.run_engine(True, mixed=True, **options),
                             self.run_engine(True, **options))
        self.run_engine(True, joint=True, prefill_relay=True, mixed=True, fail=True)

    def test_joint_pressure_and_failure_still_drain_or_fail_group(self):
        self.assertEqual(self.run_engine(True, joint=True, blocks=6, repeated=False),
                         self.run_engine(True, blocks=6, repeated=False))
        self.run_engine(True, joint=True, fail=True)

    def test_eos_discards_accepted_successor_and_never_publishes_its_token(self):
        self.assertEqual(self.run_engine(True, eos=12), self.run_engine(False, eos=12))

    def test_pending_histories_survive_pressure_and_recomputation(self):
        self.assertEqual(self.run_engine(True, blocks=6, repeated=False),
                         self.run_engine(False, blocks=6, repeated=False))

    def test_tokenwise_prefill_and_final_pending_flush(self):
        self.assertEqual(self.run_engine(True, chunk=0), self.run_engine(False, chunk=0))

    def test_async_error_propagates_before_publishing_unresolved_results(self):
        self.run_engine(True, fail=True)

    def test_prefill_relay_matches_sync_under_eos_pressure_and_joint_commands(self):
        for joint in (False,True):
            for eos in (None,10,12):
                with self.subTest(joint=joint,eos=eos):
                    self.assertEqual(self.run_engine(True,joint=joint,prefill_relay=True,eos=eos),
                                     self.run_engine(True,joint=joint,eos=eos))
        self.assertEqual(self.run_engine(True,joint=True,prefill_relay=True,blocks=6,repeated=False),
                         self.run_engine(True,joint=True,blocks=6,repeated=False))

    def test_first_token_only_and_prefill_failure(self):
        self.run_engine(True,joint=True,prefill_relay=True,max_new=1)
        self.run_engine(True,joint=True,prefill_relay=True,fail=True)

    def test_prefill_relay_has_no_archive_identity_change(self):
        from dataclasses import replace
        base=ParallelConfig('unused',decode_fastpath=True)
        self.assertEqual(base.compatibility(),replace(base,prefill_token_relay=True).compatibility())
        with self.assertRaises(ValueError):ParallelConfig('unused',prefill_token_relay=True)

    def test_joint_relay_appends_prefill_outputs_without_overwriting_decode(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch CPU check runs on the server')
        relay=TokenRelay(4,0,device='cpu')
        relay.capture_rows(torch.tensor([9,11]),('decode-a','decode-b'),1)
        relay.capture_rows(torch.tensor([17,19]),('prefill-a','prefill-b'),1,offset=2)
        self.assertEqual(relay.collect(),{'decode-a':9,'decode-b':11,'prefill-a':17,'prefill-b':19})
        self.assertEqual(relay.values[4:].tolist(),[9,11,17,19])

    def test_segments_handle_reordering_literal_tokens_and_ring_boundaries(self):
        refs = [DeviceToken(4), DeviceToken(5), 17, DeviceToken(1), DeviceToken(0)]
        plan = StepPlan(tuple(TokenTask(str(i), v, 0, i, (i,), 1, True) for i, v in enumerate(refs)))
        self.assertEqual(token_segments(plan), [(0,4,2), (3,1,1), (4,0,1)])

    def test_collected_token_retains_device_reference_until_bank_overwrite(self):
        scheduler = Scheduler(max_batch=2,max_context=16,block_size=4,num_blocks=9)
        request = Request('r',(1,2),5)
        scheduler.submit(request)
        step = scheduler.plan_iteration(token_budget=4,chunk_size=4)
        scheduler.complete_chunk(step.prefills[0], 3)
        first = scheduler.plan_iteration(token_budget=4,chunk_size=4).decode
        pending = scheduler.submit_decode(first, 0)
        scheduler.resolve_decode(pending, {'r':4})
        self.assertEqual(request.generated, [3,4])
        self.assertEqual(scheduler._task(request).token_id, DeviceToken(0,0))
        scheduler._relay_ticket = 1
        self.assertEqual(scheduler._task(request).token_id, DeviceToken(0,0))
        scheduler._relay_ticket = 2
        self.assertEqual(scheduler._task(request).token_id, 4)

    def test_torch_relay_copies_outputs_before_shared_graph_output_is_reused(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch CPU check runs on the server')
        relay = TokenRelay(4, 0, device='cpu')
        plan = StepPlan(tuple(TokenTask(str(i), i, 0, i, (i,), 1, True) for i in range(3)))
        shared = torch.tensor([9,11,13,0])
        relay.capture(shared, plan, 0)
        shared.fill_(-1)
        self.assertEqual(relay.collect(), {'0':9,'1':11,'2':13})
        refs = [DeviceToken(2), DeviceToken(0), 17]
        successor = StepPlan(tuple(TokenTask(str(i), v, 1, i, (i,), 1, True) for i,v in enumerate(refs)))
        entry = SimpleNamespace(token_ids=torch.tensor([0,0,17,0]))
        relay.resolve_inputs(entry, successor)
        self.assertEqual(entry.token_ids.tolist(), [13,9,17,0])
        relay.capture(torch.tensor([20,21,22]), successor, 1)
        relay.resolve_inputs(entry, successor)
        self.assertEqual(entry.token_ids.tolist(), [13,9,17,0])

    def test_ep_rank_local_slot_survives_ring_and_input_reuse(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch CPU check runs on the server')
        relay = TokenRelay(4, 3, device='cpu', local_slot=3)
        first = StepPlan((TokenTask('owner-3', 7, 0, 0, (0,), 1, True),))
        relay.capture(torch.tensor([41]), first, 0)
        self.assertEqual(relay.collect(), {'owner-3': 41})
        next_step = StepPlan((TokenTask('owner-3', DeviceToken(3, 0), 1, 1, (0, 1), 2, True),))
        entry = SimpleNamespace(token_ids=torch.tensor([0]))
        relay.resolve_inputs(entry, next_step)
        self.assertEqual(entry.token_ids.tolist(), [41])
        relay.capture(torch.tensor([43]), next_step, 1)
        self.assertEqual(relay.collect(), {'owner-3': 43})
        relay.resolve_inputs(entry, StepPlan((TokenTask('owner-3', DeviceToken(7, 1), 2,
                                                        2, (0, 1, 2), 3, True),)))
        self.assertEqual(entry.token_ids.tolist(), [43])

    def test_ep_owner_slot_uses_world_stride_when_batch_is_smaller(self):
        scheduler = Scheduler(max_batch=2, max_context=16, block_size=4, num_blocks=9)
        request = Request('owner-3', (1, 2), 3)
        scheduler.submit(request)
        first = scheduler.plan_iteration(token_budget=4, chunk_size=4)
        scheduler.complete_chunk(first.prefills[0], 5)
        decode = scheduler.plan_iteration(token_budget=4, chunk_size=4).decode
        pending = scheduler.submit_decode(decode, 1, slot_by_request={'owner-3': 3}, slot_stride=4)
        self.assertEqual(pending.tasks[0].request_id, 'owner-3')
        self.assertEqual(request.device_token, DeviceToken(7, 1))

    def test_ep_four_local_rows_use_distinct_rank_banks(self):
        import torch
        relay = TokenRelay(16, 3, device='cpu', local_slot=12)
        plan = StepPlan(tuple(TokenTask(str(i), i, 0, i, (i,), 1, True)
                              for i in range(4)))
        relay.capture(torch.tensor([31, 32, 33, 34]), plan, 1)
        self.assertEqual(relay.collect(), {'0': 31, '1': 32, '2': 33, '3': 34})
        entry = SimpleNamespace(token_ids=torch.zeros(4, dtype=torch.int64))
        successor = StepPlan(tuple(TokenTask(str(i), DeviceToken(28 + i, 1), 1,
                                              i, (i,), 2, True) for i in range(4)))
        relay.resolve_inputs(entry, successor)
        self.assertEqual(entry.token_ids.tolist(), [31, 32, 33, 34])


if __name__ == '__main__':
    unittest.main()
