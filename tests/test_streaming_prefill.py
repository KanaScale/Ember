"""A streaming prompt budget must preserve decode progress and saturated batches."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from ember.execution.policy import schedule_report
from ember.scheduling.scheduler import Request, Scheduler
from tests.test_mixed_prefill_budget import config


class StreamingPrefillTests(unittest.TestCase):
    def test_policy_and_archive(self):
        c = replace(config(), coalesce_requests=16, prefill_token_relay=True,
                    mixed_forward=True, batch_token_budget=2048)
        active = replace(c, streaming_prefill_tokens=512)
        self.assertEqual(c.compatibility(), active.compatibility())
        self.assertTrue(schedule_report(active)['streaming_prefill_tokens']['enabled'])
        self.assertEqual(active.schedule.iteration_options(64)['streaming_prefill_tokens'], 512)
        self.assertTrue(schedule_report(c)['streaming_ttft_ms']['enabled'])
        self.assertFalse(schedule_report(active)['streaming_ttft_ms']['enabled'])
        for changes in [dict(streaming_prefill_tokens=-1),dict(streaming_prefill_tokens=2049),
                        dict(mixed_backbone='62x32:fa2'),dict(batch_token_budget=0)]:
            with self.assertRaises(ValueError):
                replace(active, **changes)

    def test_auto_policy_and_explicit_overrides(self):
        for width in (1, 2, 4):
            with self.subTest(width=width):
                c = replace(config(), world_size=width, coalesce_requests=16,
                            prefill_token_relay=True, mixed_forward=True, batch_token_budget=2048)
                explicit = replace(c, streaming_prefill_tokens=512, streaming_ttft_ms=2000)
                self.assertEqual(c.schedule, explicit.schedule)
                self.assertEqual(c.schedule.streaming_step_ms, 100)
                self.assertEqual(replace(c, streaming_ttft_ms=0).schedule,
                                 replace(c, streaming_prefill_tokens=512).schedule)
                self.assertEqual(replace(c, streaming_ttft_ms=750).schedule.streaming_ttft_ms, 750)
                off = replace(c, streaming_prefill_tokens=0)
                self.assertEqual(c.compatibility(), off.compatibility())
                self.assertEqual(c.compatibility(), explicit.compatibility())
                for cfg in (off, replace(c, batch_token_budget=512),
                            replace(c, batch_token_budget=0), config()):
                    self.assertEqual(cfg.schedule.streaming_ttft_ms, 0)
                    self.assertNotIn('streaming_prefill_tokens', cfg.schedule.iteration_options(64))
                if width == 4:
                    self.assertFalse(replace(c, mixed_backbone='62x32:fa2').schedule.streaming_prefill_tokens)

    def test_cli_uses_default_policy_and_keeps_zero(self):
        from ember.cli import main
        args = ('--model model --mode load --archive archive --tp-size 4 --max-batch 64 '
                '--max-context 4096 --decode-fastpath --operator-resources --worker-prepare-overlap '
                '--prefill-chunk-size 128 --prefill-decode-overlap --prefill-graphs --coalesce-prefill '
                '--coalesce-requests 16 --prefill-token-relay --mixed-forward --batch-token-budget 2048')
        for flags, expected in [('', (512, 2000)), ('--streaming-prefill-tokens 0', (0, 0)),
                                ('--streaming-ttft-ms 0', (512, 0))]:
            with patch('ember.distributed.engine.DistributedEngine', side_effect=StopIteration) as engine:
                with self.assertRaises(StopIteration):
                    main((args + ' ' + flags).split())
                plan = engine.call_args.args[0].schedule
                self.assertEqual((plan.streaming_prefill_tokens, plan.streaming_ttft_ms), expected)

    def test_deadline_policy_uses_runtime_only_fields(self):
        cfg = replace(config(), coalesce_requests=16, prefill_token_relay=True, mixed_forward=True,
                      batch_token_budget=2048, streaming_prefill_tokens=512)
        tuned = replace(cfg, streaming_ttft_ms=2000)
        self.assertEqual(tuned.compatibility(), cfg.compatibility())
        self.assertEqual(tuned.schedule.iteration_options(64), cfg.schedule.iteration_options(64))
        self.assertTrue(schedule_report(tuned)['streaming_ttft_ms']['enabled'])
        for invalid in [dict(streaming_ttft_ms=-1), dict(streaming_step_ms=0),
                        dict(streaming_prefill_tokens=0)]:
            with self.assertRaises(ValueError):
                replace(tuned, **invalid)

    def test_recovery_is_opt_in_and_runtime_only(self):
        c = replace(config(), coalesce_requests=16, prefill_token_relay=True, mixed_forward=True,
                    batch_token_budget=2048)
        self.assertFalse(c.schedule.recover_backlog)
        enabled = replace(c, recover_backlog=True)
        self.assertTrue(enabled.schedule.recover_backlog)
        self.assertEqual(c.compatibility(), enabled.compatibility())
        with self.assertRaisesRegex(ValueError, 'recover_backlog'):
            replace(enabled, streaming_ttft_ms=0)

    def test_backlog_drain_respects_deadlines_and_fifo(self):
        s = Scheduler(max_batch=8, max_context=256, block_size=16, num_blocks=128)
        s.configure_graph_schedule('pack', ())
        s.configure_prefill_deadline(2000, 100, True)
        opts = dict(token_budget=128,chunk_size=128,batch_token_budget=128,streaming_prefill_tokens=32)
        for i in range(7):
            s.submit(Request(str(i),(i,),6))
        for chunk in s.plan_iteration(**opts).prefills:
            s.complete_chunk(chunk, 7)
        with patch('ember.scheduling.scheduler.perf_counter_ns',return_value=4_000_000_000):
            s.submit(Request('old',(10,)*10,1,arrival_ns=1_000_000_000))
            plan = s.plan_iteration(**opts)
            self.assertEqual(plan.prefills[0].request_id,'old')
            s.complete_chunk(plan.prefills[0], 4)
            s.submit(Request('fresh',(11,)*80,4,arrival_ns=4_000_000_000))
            plan = s.plan_iteration(**opts)
            self.assertFalse(plan.prefills)
            self.assertEqual(len(plan.decode.tasks),7)
            self.assertEqual(s.graph_stats['drain_steps'],1)
        with patch('ember.scheduling.scheduler.perf_counter_ns',return_value=5_750_000_000):
            self.assertEqual(s.plan_iteration(**opts).prefills[0].request_id,'fresh')

    def test_pacing_is_bounded_and_resets_at_idle(self):
        s = Scheduler(max_batch=8, max_context=256, block_size=16, num_blocks=128)
        s.configure_prefill_deadline(2000, 100, True)
        opts = dict(token_budget=128,chunk_size=128,batch_token_budget=128,streaming_prefill_tokens=32)
        with patch('ember.scheduling.scheduler.perf_counter_ns',return_value=3_000_000_000):
            for i in range(7):
                s.submit(Request(str(i),(i,),8,arrival_ns=3_000_000_000))
            for chunk in s.plan_iteration(**opts).prefills:
                s.complete_chunk(chunk, 7)
            s.submit(Request('late',(11,),1,arrival_ns=0))
            s.complete_chunk(s.plan_iteration(**opts).prefills[0], 5)
            s.submit(Request('next',(10,)*50,1,arrival_ns=3_000_000_000))
            for _ in range(3):
                plan = s.plan_iteration(**opts)
                self.assertFalse(plan.prefills)
                s.complete(plan.decode,{k.request_id:7 for k in plan.decode.tasks})
            plan = s.plan_iteration(**opts)
            self.assertEqual(plan.prefills[0].request_id,'next')
            s.complete_chunk(plan.prefills[0],4)
            while s.has_work:
                step = s.plan_iteration(**opts).decode
                s.complete(step,{k.request_id:7 for k in step.tasks})
            s.submit(Request('idle',(20,),1))
            self.assertFalse(s._recovering)
            self.assertEqual(s._drain_left,0)

    def test_fifo_slack_and_cached_rows(self):
        s = Scheduler(max_batch=8,max_context=512,block_size=16,num_blocks=128)
        a = Request('a',(1,)*128,4,arrival_ns=1000)
        b = Request('b',(2,)*32,4,arrival_ns=1010)
        with patch('ember.scheduling.scheduler.perf_counter_ns',return_value=1100):
            self.assertFalse(s._prefill_at_risk([a,b],32,240,30))
            self.assertTrue(s._prefill_at_risk([a,b],32,239,30))
            a.processed = 32
            self.assertFalse(s._prefill_at_risk([a,b],32,239,30))
            self.assertTrue(s._prefill_at_risk([b],32,80,30))

    def test_deadline_releases_cap_without_consuming_decode_rows(self):
        with patch('ember.scheduling.scheduler.perf_counter_ns',return_value=1_000_000_000):
            self.assertEqual(self.plan(2, 2, target=600).token_count, 34)
            self.assertEqual(self.plan(2, 2, target=599).token_count, 128)
            self.assertEqual(self.plan(2, 2, target=0).token_count, 34)

    def plan(self, decoders, prompts, limit=32, slots=8, target=0):
        s = Scheduler(max_batch=slots, max_context=512, block_size=16, num_blocks=1024)
        s.configure_graph_schedule('pack', ())
        for i in range(decoders):
            s.submit(Request(f'd{i}', (i,), 8))
        if decoders:
            for c in s.plan_iteration(token_budget=192, chunk_size=128).prefills:
                s.complete_chunk(c, 7)
        for i in range(prompts):
            s.submit(Request(f'p{i}', tuple([100+i]*80), 4, arrival_ns=900_000_000))
        s.configure_prefill_deadline(target, 100)
        plan = s.plan_iteration(token_budget=192, chunk_size=128, batch_token_budget=128,
                                streaming_prefill_tokens=limit)
        self.assertEqual(len(plan.decode.tasks), decoders)
        return plan

    def test_only_mixed_under_admission_headroom(self):
        self.assertEqual(self.plan(3, 2).token_count, 35)
        self.assertEqual(self.plan(4, 2, slots=8).token_count, 36)
        self.assertEqual(self.plan(5, 2, slots=8).token_count, 128)
        self.assertEqual(self.plan(2, 2, limit=96).token_count, 98)
        self.assertEqual(self.plan(0, 2).token_count, 128)
        self.assertEqual(self.plan(3, 0).token_count, 3)
        self.assertEqual(self.plan(3, 2, limit=0).token_count, 128)
        self.assertEqual(self.plan(3, 2, slots=5).token_count, 128)
        self.assertEqual(self.plan(3, 3, slots=5).token_count, 128)
        self.assertEqual(self.plan(3, 2, limit=128).token_count, 128)
