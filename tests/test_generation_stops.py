import json
from pathlib import Path
import tempfile
import queue
import threading
from types import SimpleNamespace
import unittest

from ember.scheduling.generation import StopTokens
from ember.scheduling.scheduler import Request, Scheduler
from ember.distributed.engine import DistributedEngine


class GenerationStopsTests(unittest.TestCase):
    def test_coordinator_freezes_all_generation_stops_at_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'generation_config.json').write_text('{"eos_token_id": [3, 7, 9]}')
            engine = object.__new__(DistributedEngine)
            engine.tokenizer = SimpleNamespace(eos_token_id=3, encode=lambda *a, **k: [1, 2])
            engine.stop_tokens = StopTokens(directory, 3)
            engine._queue, engine._lock = queue.Queue(), threading.Lock()
            engine.profile = engine._closing = False
            engine._failure, engine.state = None, 'ready'
            engine.submit_many(['first', 'second'])
            items = engine._queue.get_nowait()
            engine.tokenizer.eos_token_id = None
            self.assertEqual([r.eos_token_ids for r, *_ in items], [(3, 7, 9)] * 2)
            engine.submit_many(['fixed length'])
            self.assertEqual(engine._queue.get_nowait()[0][0].eos_token_ids, ())

    def test_generation_defaults_and_existing_benchmark_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'config.json').write_text(json.dumps({'eos_token_id': 3}))
            (root/'generation_config.json').write_text(json.dumps({'eos_token_id': [3, 7, 9]}))
            stops = StopTokens(root, 3)
            self.assertEqual(stops.resolve(3), (3, 7, 9))
            self.assertEqual(stops.resolve(None), ())
            self.assertEqual(stops.resolve(11), (11,))
            (root/'generation_config.json').write_text('{"eos_token_id": null}')
            self.assertEqual(StopTokens(root, 3).resolve(3), ())

    def test_each_stop_token_releases_request_on_all_completion_paths(self):
        for path in ('decode', 'chunk', 'full'):
            for stop in (7, 9):
                with self.subTest(path=path, stop=stop):
                    scheduler = Scheduler(max_batch=2, max_context=16, block_size=4, num_blocks=5)
                    request = Request('a', (1, 2), 8, eos_token_id=(7, 9))
                    scheduler.submit(request)
                    if path == 'chunk':
                        plan = scheduler.plan_iteration(token_budget=8, chunk_size=8)
                        scheduler.complete_copies(plan.copies)
                        done = scheduler.complete_chunk(plan.prefills[0], stop)
                    elif path == 'full':
                        scheduler.plan()
                        scheduler.full_prefill_slots('a')
                        done = scheduler.complete_full_prefill('a', stop)
                    else:
                        scheduler.complete(scheduler.plan(), {})
                        done = scheduler.complete(scheduler.plan(), {'a': stop})
                    self.assertEqual(done, [request])
                    self.assertEqual(request.generated, [stop])
                    self.assertFalse(scheduler.has_work)
                    scheduler.prefix.clear()
                    self.assertEqual(scheduler.blocks.free_count, 4)


if __name__ == '__main__':
    unittest.main()
