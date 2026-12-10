"""Real AIPerf against the native facade backed only by a CPU fake engine."""
from contextlib import contextmanager
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from .core import AIPERF_VERSION, plan, prepare, write
from .ember_server import CompletionServer


class FakeEngine:
    state = 'ready'
    config = SimpleNamespace(max_context=4096)

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        eos = tokenizer.eos_token_id
        self.stop_tokens = SimpleNamespace(resolve=lambda current: (eos,) if current == eos else ())
        self.requests = []
        self.token = tokenizer.encode(' hello', add_special_tokens=False)
        if len(self.token) != 1:
            raise ValueError('CPU smoke expects the fixture word to be one token')

    def generate_stream(self, prompt, count):
        self.requests.append({'prompt': prompt, 'max_tokens': count})
        def events():
            for i in range(1, count + 1):
                time.sleep(.002)
                yield self.token * i
        return events()


@contextmanager
def serving(tokenizer):
    engine = FakeEngine(tokenizer)
    server = CompletionServer(('127.0.0.1', 0), engine, 'ember-cpu-mock', ignore_eos=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def smoke(executable, tokenizer, output):
    from transformers import AutoTokenizer
    from .runner import execute
    from .report import summarize
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    with serving(tok) as server:
        config = {'schema_version': 1, 'client_version': AIPERF_VERSION, 'model': server.model,
                  'tokenizer': str(Path(tokenizer).resolve()), 'gpus': [4, 5, 6, 7], 'max_context': 4096,
                  'slo_ms': {'ttft': 2000, 'request_mean_itl': 100},
                  'targets': {'mock': {'framework': 'cpu_mock', 'url': f'http://127.0.0.1:{server.server_port}'}},
                  'scenarios': [{'name': 'smoke', 'case': 'smoke', 'load': 'concurrency',
                                 'concurrency': 2, 'requests': 2, 'cache': 'full_prompt_warm'},
                                {'name': 'rate', 'case': 'smoke', 'load': 'rate', 'request_rate': 10,
                                 'arrival': 'constant', 'requests': 2, 'cache': 'cold'}]}
        texts = ['A small CPU protocol test.', 'Another CPU protocol test.']
        fixture = {'cases': [{'name': 'smoke', 'output_tokens': 8, 'prompts': [
            {'text': text, 'input_ids': tok.encode(text, add_special_tokens=True)} for text in texts]}]}
        write(output / 'suite.json', config)
        write(output / 'fixture.json', fixture)
        prepare(output / 'suite.json', output / 'fixture.json', output / 'prepared')
        runs = []
        for scenario in config['scenarios']:
            run = output / scenario['name']
            planned = plan(output / 'prepared', 'mock', scenario['name'], run, executable)
            execute(planned, run, cpu_mock=True)
            runs.append(run)
        write(output / 'received-requests.json', server.engine.requests)
        summarize(runs, output / 'report')
        if len(server.engine.requests) != 6:
            raise AssertionError('Unexpected warmup or measured traffic')
        return {'passed': True, 'cpu_mock': True, 'requests_seen': len(server.engine.requests),
                'output': str(output), 'gpu_experiments': False}
