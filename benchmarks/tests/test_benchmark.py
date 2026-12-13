import copy
from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks.core import prepare, plan, read, validate, write
from benchmarks.ember_server import CompletionServer
from benchmarks.protocol import parse_completion
from benchmarks.report import normalize, summarize
from benchmarks.runner import execute, verify_lease
from benchmarks.stream_audit import audit_stream


class Tokenizer:
    eos_token_id = 99

    def encode(self, text, **kw): return list(text.encode())
    def decode(self, ids, **kw): return bytes(i for i in ids if i != 99).decode(errors='replace')


class FakeEngine:
    state = 'ready'
    config = SimpleNamespace(max_context=4096)

    def __init__(self):
        self.tokenizer = Tokenizer()
        self.stop_tokens = SimpleNamespace(resolve=lambda eos: (99,) if eos is not None else ())
        self.drained = False

    def generate_stream(self, prompt, count, *, prompt_token_ids=None, arrival_ns=None):
        self.arrival_ns = arrival_ns
        self.prompt_token_ids = prompt_token_ids
        ids = list('你 hi'.encode()) + [99]
        for i in range(1, min(count, len(ids)) + 1): yield ids[:i]
        self.drained = True


@contextmanager
def native_server():
    engine = FakeEngine()
    server = CompletionServer(('127.0.0.1', 0), engine, 'test')
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try: yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class ProtocolTests(unittest.TestCase):
    def test_rejects_unsupported_features(self):
        for override in ({'temperature': .5}, {'n': 2}, {'max_tokens': True}, {'prompt': []},
                         {'stop': 'x'}, {'logprobs': 2}, {'stream': 'true'}, {'stream_options': []},
                         {'stream_options': {'continuous_usage_stats': True}},
                         {'stream_options': {'continuous_usage_stats': 1, 'include_usage': True}},
                         {'presence_penalty': 1}, {'model': 'bad'}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                parse_completion({'model': 'test', 'prompt': 'hello', **override}, 'test')

    def test_upstream_arrival_uses_host_clock(self):
        with native_server() as server:
            for arrival, status in [('123', 200), ('-1', 400), (str(10**30), 400)]:
                c = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
                c.request('POST', '/v1/completions',
                          json.dumps({'model': 'test', 'prompt': 'prompt', 'max_tokens': 7}),
                          {'Content-Type': 'application/json', 'X-Ember-Arrival-Ns': arrival})
                response = c.getresponse()
                self.assertEqual(response.status, status)
                response.read()
                c.close()
                self.assertEqual(server.engine.arrival_ns, 123)

    def test_native_unicode_usage_finish_and_nonstream_match(self):
        with native_server() as server:
            def call(stream, continuous=False):
                c = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
                c.request('POST', '/v1/completions', json.dumps({'model': 'test', 'prompt': 'prompt',
                    'max_tokens': 7, 'stream': stream, 'stream_options': {'include_usage': True,
                        'continuous_usage_stats': continuous}}),
                    {'Content-Type': 'application/json'})
                r = c.getresponse(); self.assertEqual(r.status, 200)
                data = r.read(); c.close(); return data.decode()
            server.token_records = []
            sse = call(True)
            record, = server.token_records
            self.assertEqual(record['token_ids'], list('你 hi'.encode()) + [99])
            self.assertEqual(len(record['perf_ns']), 7)
            self.assertEqual(record['perf_ns'], sorted(record['perf_ns']))
            packets = [json.loads(line[6:]) for line in sse.splitlines() if line.startswith('data: {')]
            text = ''.join(c['text'] for p in packets for c in p['choices'])
            self.assertEqual(text, '你 hi')
            self.assertNotIn('\ufffd', text)
            self.assertTrue(sse.endswith('data: [DONE]\n\n'))
            self.assertEqual(packets[-2]['choices'][0]['finish_reason'], 'stop')
            self.assertEqual(packets[-1]['usage']['completion_tokens'], 7)
            self.assertNotIn('usage', packets[0])
            self.assertEqual(json.loads(call(False))['choices'][0]['text'], text)
            counts = [json.loads(s[6:])['usage']['completion_tokens']
                      for s in call(True, True).splitlines() if s.startswith('data: {')]
            self.assertEqual(counts, [3, 4, 5, 6, 7, 7])
            self.assertTrue(server.engine.drained)
            self.assertEqual(server.engine.prompt_token_ids, list(b'prompt'))

    def test_native_validates_before_submission(self):
        with native_server() as server:
            c = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=3)
            c.request('POST', '/v1/completions', json.dumps({'model': 'test', 'prompt': 'p', 'ignore_eos': True}))
            r = c.getresponse(); self.assertEqual(r.status, 400); r.read(); c.close()
            self.assertFalse(server.engine.drained)


    def test_steady_window_counts_tokens_and_in_flight_requests(self):
        from experiments.load_init_ablation.steady import window
        requests = {k: dict(start=0, end=10**10, text_sha256=k) for k in 'ab'}
        records = [dict(prompt_sha256=k, text_sha256=k, token_ids=[1,2,3,4],
                        perf_ns=[n * 10**9 for n in range(i, 9, 2)])
                   for i,k in enumerate('ab', 1)]
        result = window(records, requests, 4)
        self.assertEqual(result['steady_tokens'], 4)
        self.assertEqual(result['steady_seconds'], 4)
        self.assertEqual(result['steady_tps'], 1)
        self.assertEqual(result['mean_concurrency'], 2)
        with self.assertRaises(AssertionError):
            window([records[0], records[0]], requests, 4)
        records[0]['perf_ns'].pop()
        with self.assertRaises(AssertionError):
            window(records, requests, 4)


class PreparedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = {'schema_version': 1, 'client_version': '0.14.0', 'model': 'test', 'tokenizer': 'local',
            'gpus': [4, 5, 6, 7], 'max_context': 4096,
            'targets': {name: {'framework': name, 'url': f'http://127.0.0.1:{port}'} for name, port in [('ember', 32280), ('sglang', 32281), ('vllm', 32282)]},
            'scenarios': [{'name': 'test', 'case': 'case', 'load': 'concurrency', 'concurrency': 1, 'requests': 1, 'cache': 'cold'}]}
        self.fixture = {'cases': [{'name': 'case', 'output_tokens': 8, 'prompts': [{'text': 'x' * 128, 'input_ids': [120] * 128}]}]}

    def prepared(self):
        write(self.root/'config.json', self.config); write(self.root/'fixture.json', self.fixture)
        return prepare(self.root/'config.json', self.root/'fixture.json', self.root/'prepared', tokenizer=Tokenizer())

    def test_targets_share_frozen_data(self):
        self.prepared()
        plans = [plan(self.root/'prepared', name, 'test', self.root/name) for name in self.config['targets']]
        self.assertEqual(len({p['dataset']['sha256'] for p in plans}), 1)
        self.assertEqual(len({p['suite_sha256'] for p in plans}), 1)
        self.assertTrue(all('--no-gpu-telemetry' in p['stages'][0]['command'] for p in plans))

    def test_alternate_tp4_group_is_preserved_in_client_plan(self):
        self.config['gpus'] = [0, 1, 2, 3]
        self.prepared()
        self.assertEqual(plan(self.root/'prepared', 'ember', 'test', self.root/'run')['gpus'], [0, 1, 2, 3])

    def test_tamper_is_rejected(self):
        self.prepared(); (self.root/'prepared/test.jsonl').write_text('changed')
        with self.assertRaises(ValueError): plan(self.root/'prepared', 'ember', 'test', self.root/'run')

    def test_rate_has_unique_exact_length_rows(self):
        s = self.config['scenarios'][0]; s.update(load='rate', request_rate=2, requests=4); del s['concurrency']
        result = self.prepared()['scenarios']['test']
        self.assertEqual(result['input_lengths'], [128] * 4)
        self.assertEqual(len(set((self.root/'prepared/test.jsonl').read_text().splitlines())), 4)
        cmd = plan(self.root/'prepared', 'ember', 'test', self.root/'run')['stages'][0]['command']
        self.assertIn('--request-rate', cmd); self.assertNotIn('--concurrency', cmd)

    def test_warmup_is_separate_and_sequential(self):
        self.config['scenarios'][0]['cache'] = 'full_prompt_warm'; self.prepared()
        stages = plan(self.root/'prepared', 'ember', 'test', self.root/'run')['stages']
        self.assertEqual([s['name'] for s in stages], ['warmup', 'measure'])
        self.assertIn('sequential', stages[0]['command'])
        self.assertNotEqual(stages[0]['command'], stages[1]['command'])

    def test_rejects_mixed_load_semantics(self):
        self.config['scenarios'][0]['request_rate'] = 1
        with self.assertRaises(ValueError): validate(self.config)

    def test_rejects_remote_measurement(self):
        self.config['targets']['ember']['url'] = 'http://h20:32280'
        with self.assertRaises(ValueError): validate(self.config)

    def test_failure_leaves_run_record(self):
        self.prepared(); p = plan(self.root/'prepared', 'ember', 'test', self.root/'run', 'missing-aiperf')
        with self.assertRaises(FileNotFoundError): execute(p, self.root/'run', cpu_mock=True)
        self.assertFalse(read(self.root/'run/run.json')['passed'])

    def test_run_without_execute_has_no_network(self):
        from benchmarks.cli import main
        self.prepared()
        argv = ['benchmark', 'run', '--prepared', str(self.root/'prepared'), '--target', 'ember',
                '--scenario', 'test', '--output', str(self.root/'run')]
        with patch('sys.argv', argv), patch('builtins.print'), patch('benchmarks.runner.execute') as execute_mock:
            main(); execute_mock.assert_not_called()
        self.assertFalse((self.root/'run').exists())


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = {'schema_version': '1.7', 'is_complete': True, 'request_count': {'unit': 'requests', 'avg': 2}}
        self.planned = {'expected_requests': 2, 'dataset': {'output_tokens': 8}, 'slo_ms': {'ttft': 10, 'request_mean_itl': 3}}
        self.records = [{'metadata': {'x_request_id': str(i)}, 'metrics': {
            'usage_completion_tokens': {'unit': 'tokens', 'value': 8}, 'time_to_first_token': {'unit': 'ms', 'value': ttft},
            'inter_token_latency': {'unit': 'ms', 'value': 2}}} for i, ttft in enumerate([5, 20])]
        self.raw = [{'metadata': {'x_request_id': str(i)}, 'status': 200, 'start_perf_ns': i * 100000000,
                     'responses': [{'perf_ns': i*100000000 + ttft*1000000, 'packets': [
                        {'name': 'data', 'value': json.dumps({'choices': [{'index': 0, 'text': 'hello', 'finish_reason': 'length'}],
                            'usage': {'completion_tokens': 8}})}]},
                        {'perf_ns': 1000000000 + i * 100000000, 'packets': [{'name': 'data', 'value': '[DONE]'}]}]}
                    for i,ttft in enumerate([5,20])]

    def report(self):
        write(self.root/'profile_export_aiperf.json', self.data)
        for name, data in [('profile_export.jsonl', self.records), ('profile_export_raw.jsonl', self.raw)]:
            (self.root/name).write_text(''.join(json.dumps(x)+'\n' for x in data))
        return normalize(self.root/'profile_export_aiperf.json', self.planned)

    def test_goodput_uses_per_request_slo_and_monotonic_interval(self):
        r = self.report(); self.assertTrue(r['validated']); self.assertEqual(r['good_requests'], 1)
        self.assertAlmostEqual(r['goodput_requests_per_second'], 1/1.1)
        self.assertIsNone(r['metrics']['content_chunk_gap_ms'])

    def test_wrong_output_length_is_not_a_win(self):
        self.records[0]['metrics']['usage_completion_tokens']['value'] = 7
        self.assertFalse(self.report()['validated'])

    def test_missing_requests_rejected(self):
        self.records.pop(); self.assertFalse(self.report()['validated'])

    def test_duplicate_ids_rejected(self):
        self.records[1]['metadata']['x_request_id'] = '0'; self.assertFalse(self.report()['validated'])

    def test_errors_and_cancellation_rejected(self):
        self.data['was_cancelled'] = True; self.assertFalse(self.report()['validated'])

    def test_unit_mismatch_not_silently_converted(self):
        self.data['time_to_first_token'] = {'unit': 'sec', 'avg': 1}
        with self.assertRaises(ValueError): self.report()

    def test_failed_request_is_not_counted_good(self):
        self.records[0]['error'] = {'message': 'timeout'}
        r = self.report(); self.assertFalse(r['validated']); self.assertEqual(r['good_requests'], 0)

    def test_http_200_without_done_fails(self):
        self.raw[0]['responses'].pop(); self.assertFalse(self.report()['validated'])

    def test_token_ids_are_not_completion_text(self):
        self.raw[0]['responses'][0]['packets'][0]['value'] = json.dumps({'output_ids': [1]*8})
        self.assertFalse(self.report()['validated'])

    def test_empty_stream_with_usage_fails(self):
        self.raw[0]['responses'][0]['packets'][0]['value'] = json.dumps({'choices': [], 'usage': {'completion_tokens': 8}})
        self.assertFalse(self.report()['validated'])

    def test_stream_error_after_content_fails(self):
        self.raw[0]['responses'][0]['packets'].append({'name': 'data', 'value': json.dumps({'error': {'message': 'failed'}})})
        self.assertFalse(self.report()['validated'])

    def test_zero_or_wrong_ttft_is_not_success(self):
        self.records[0]['metrics']['time_to_first_token']['value'] = 0
        self.assertFalse(self.report()['validated'])

    def test_empty_initial_chunk_does_not_set_ttft(self):
        self.raw[0]['responses'].insert(0, {'perf_ns': 1000000, 'packets': [{'name':'data', 'value':json.dumps({
            'choices':[{'index':0,'text':'','finish_reason':None}]})}]})
        self.assertTrue(self.report()['validated'])

    def test_comparison_separates_datasets_and_mocks(self):
        runs = []
        for i, (sha, mock, purpose) in enumerate([('a', False, 'serving-benchmark'),
                ('b', False, 'serving-benchmark'), ('a', True, 'serving-benchmark'), ('a', False, 'protocol-smoke-only')]):
            p = self.root/str(i); p.mkdir(); runs.append(p)
            write(p/'run.json', {'passed': False, 'cpu_mock': mock})
            write(p/'server.json', {'purpose': purpose})
            write(p/'plan.json', {'target': 'ember', 'framework': 'ember', 'scenario': 'test',
                  'suite_sha256': 'suite', 'dataset': {'sha256': sha}, 'client_version': '0.14.0', 'model': 'test'})
        summarize(runs, self.root/'report')
        self.assertEqual(len(read(self.root/'report/summary.json')['comparisons']), 4)
        with self.assertRaises(ValueError): summarize([runs[0], runs[0]], self.root/'duplicate')


class AllocationTests(unittest.TestCase):
    def test_latest_baseline_rejects_stale_install(self):
        from benchmarks.upstream import verify_latest
        from io import BytesIO
        metadata = {'info': {'version': '1.0.0'}, 'releases': {'1.0.0': [{'yanked': False}]}}
        config = {'sglang': {'python': '/test/python', 'version': '1.0.0'}}
        with patch('urllib.request.urlopen', return_value=BytesIO(json.dumps(metadata).encode())), \
                patch('subprocess.check_output', return_value='0.5.23\n'), self.assertRaises(ValueError):
            verify_latest(config, ['sglang'])
        with patch('urllib.request.urlopen', return_value=BytesIO(json.dumps(metadata).encode())), \
                patch('subprocess.check_output', return_value='1.0.0\n'):
            self.assertEqual(verify_latest(config, ['ember','sglang'])['frameworks']['sglang']['version'], '1.0.0')

    def test_native_baseline_does_not_inherit_foundry_overlay(self):
        from benchmarks.upstream import native_environment
        with patch.dict('os.environ', {'PYTHONPATH': '/old/overlay', 'LD_PRELOAD': '/old/lib.so',
                                      'SGLANG_TEST': '1', 'EMBER_TEST': '1'}):
            env = native_environment()
        self.assertNotIn('PYTHONPATH', env)
        self.assertNotIn('LD_PRELOAD', env)
        self.assertNotIn('SGLANG_TEST', env)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '4,5,6,7')

    def test_reference_matching_uses_prompt_not_completion_order(self):
        from benchmarks.gpu_smoke import check_outputs
        raw = []
        for text in ('b','a'):
            raw.append({'metadata': {'x_request_id': text}, 'payload': {'prompt': 'prompt-'+text},
                'status':200, 'start_perf_ns':0, 'responses':[
                    {'perf_ns':1000,'packets':[{'name':'data','value':json.dumps({
                        'choices':[{'index':0,'text':text,'finish_reason':'length'}],
                        'usage':{'completion_tokens':1}})}]},
                    {'perf_ns':2000,'packets':[{'name':'data','value':'[DONE]'}]}]})
        checks = check_outputs(raw, {'prompt-a':[97], 'prompt-b':[98]}, Tokenizer(), 1)
        self.assertTrue(all(c['retokenized_ids_match_reference'] for c in checks))
        self.assertEqual([c['text'] for c in checks], ['b','a'])

    def test_expired_or_partial_allocation_cannot_send_traffic(self):
        state = {'monitor': {'fresh': True, 'error': None}, 'now': '2026-12-08T10:00:00+00:00',
                 'my_allocations': [{'id': 'r_test', 'state': 'active', 'active_gpu_ids': [4,5,6,7],
                  'start': '2026-12-08T09:00:00+00:00', 'end': '2026-12-08T11:00:00+00:00'}]}
        with patch('subprocess.check_output', return_value=json.dumps(state)):
            self.assertEqual(verify_lease('r_test', [4,5,6,7]), state)
        for changes in ({'end': '2026-12-08T10:00:00+00:00'}, {'active_gpu_ids': [4,5]}):
            bad = copy.deepcopy(state); bad['my_allocations'][0].update(changes)
            with patch('subprocess.check_output', return_value=json.dumps(bad)), self.assertRaises(RuntimeError):
                verify_lease('r_test', [4,5,6,7])


if __name__ == '__main__': unittest.main()
