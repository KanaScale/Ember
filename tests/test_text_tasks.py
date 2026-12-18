"""Task isolation, CPU real forward and HTTP dispatch without CUDA or downloads."""
from http.server import ThreadingHTTPServer
import json
from threading import Event, Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers

from ember.cli import _make_handler
from ember.distributed.text_worker import TextWorker
from ember.execution.text_protocol import TextCodec, TextConfig
from ember.models.qwen3 import Qwen3Config, Qwen3ForCausalLM


@pytest.fixture
def checkpoint(tmp_path):
    tok = Tokenizer(models.WordLevel({'<unk>':0, 'no':1, 'yes':2, 'abc':3, 'def':4, 'ghi':5},
                                     unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path/'tokenizer.json'))
    cfg = dict(model_type='qwen3', hidden_size=16, intermediate_size=24, num_hidden_layers=2,
               num_attention_heads=4, num_key_value_heads=2, head_dim=4, vocab_size=32,
               max_position_embeddings=256, tie_word_embeddings=True, rope_theta=10000)
    (tmp_path/'config.json').write_text(json.dumps(cfg))
    torch.manual_seed(38)
    model = Qwen3ForCausalLM(Qwen3Config.from_dict(cfg))
    save_file(dict(model.named_parameters()), tmp_path/'model.safetensors')
    return str(tmp_path)


def options(path, task):
    return TextConfig(path, task, 128, 2, device='cpu', dtype='float32')


def test_no_decode_and_padding(checkpoint):
    e = TextWorker(options(checkpoint, 'embed'))
    try:
        rows = ['abc def', 'abc', 'ghi def abc']
        got = e.submit_task(dict(input=rows)).result()
        assert e.execution.state is None and e.execution.cache is None and not e.execution.graphs.entries
        assert e.execution.graph_kind == 'prefill' and got['usage']['total_tokens']==6
        assert [d['index'] for d in got['data']] == [0,1,2]
        for d, text in zip(got['data'], rows):
            actual = torch.tensor(d['embedding'])
            solo = e.submit_task(dict(input=e.tokenizer.encode(text))).result()
            torch.testing.assert_close(actual, torch.tensor(solo['data'][0]['embedding']))
            torch.testing.assert_close(actual.norm(), torch.tensor(1.))
        for value in [None, [], '', [True], [33], [[-1]], ['abc',[1]], ['abc '*129]]:
            with pytest.raises(ValueError):
                e.submit_task(dict(input=value))
    finally:
        e.close()


def test_truncation_keeps_suffix(checkpoint):
    codec = TextCodec(options(checkpoint,'rerank'))
    q = dict(query='abc', documents=['def '*200])
    row, = codec.prepare(q)
    assert len(row)==128 and list(row[-len(codec.suffix):]) == codec.suffix
    for extra in (dict(top_n=0), dict(truncate=False), dict(query='abc '*160), dict(top_n=True)):
        with pytest.raises(ValueError):
            codec.prepare({**q, **extra})


def test_cross_request_batch_and_abort(checkpoint):
    e = TextWorker(options(checkpoint,'embed'))
    ready, resume = Event(), Event()
    pool = e.execution.pool
    def hold(rows):
        ready.set()
        assert resume.wait(5)
        return pool(rows)
    e.execution.pool = hold
    try:
        first = e.submit_task(dict(input='abc'))
        assert ready.wait(5)
        skip = e.submit_task(dict(input='def'))
        skip.abort()
        a = e.submit_task(dict(input=['abc','def']))
        b = e.submit_task(dict(input='ghi'))
        resume.set()
        assert skip.cancelled()
        assert len(first.result(timeout=5)['data']) == 1
        a.result(timeout=5)
        b.result(timeout=5)
        assert e.counters['dropped']==1 and e.counters['combined_batches']>=1
    finally:
        resume.set()
        e.close()


@pytest.mark.parametrize('task', ['embed','rerank'])
def test_http_task(checkpoint, task):
    e = TextWorker(options(checkpoint,task))
    server = ThreadingHTTPServer(('127.0.0.1',0),_make_handler(e))
    thread = Thread(target=server.serve_forever,daemon=True)
    thread.start()
    def post(body, path=e.endpoint):
        req = Request(f'http://127.0.0.1:{server.server_port}'+path, data=json.dumps(body).encode())
        with urlopen(req,timeout=6) as r:
            return json.load(r)
    try:
        if task=='embed':
            out = post(dict(input=['abc','def']))
            assert len(out['data'])==2 and out['usage']['prompt_tokens']==2
        else:
            out = post(dict(query='abc',documents=['def','def','def'],top_n=2,return_documents=True))
            assert [r['index'] for r in out['results']]==[0,1]
            assert out['results'][0]['document']['text']=='def'
        with urlopen(f'http://127.0.0.1:{server.server_port}/metrics') as r:
            metrics=r.read().decode()
        assert 'ember_v1_requests_total 1\n' in metrics
        assert 'ember_v1_queue_seconds_count 1\n' in metrics
        assert f'ember_v1_prompt_tokens_total {out["usage"]["prompt_tokens"]}\n' in metrics
        for data, path, status in [({},e.endpoint,400), ({'model':'missing'},e.endpoint,404), ({},'/generate',404)]:
            with pytest.raises(HTTPError) as exc:
                post(data,path)
            assert exc.value.code==status
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        e.close()


def test_priority_deadlines_and_http_limits(checkpoint):
    from dataclasses import replace
    from time import sleep
    e=TextWorker(replace(options(checkpoint,'embed'),max_batch=1,max_inflight_requests=5,max_inflight_tokens=6))
    server=ThreadingHTTPServer(('127.0.0.1',0),_make_handler(e))
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    started,resume=Event(),Event()
    order=[]
    original=e.execution.pool
    def hold(rows):
        order.append(rows[0][0])
        if not started.is_set():
            started.set()
            assert resume.wait(5)
        return original(rows)
    e.execution.pool=hold
    try:
        held=e.submit_task(dict(input='abc'))
        assert started.wait(5)
        a=e.submit_task(dict(input='ghi'))
        b=e.submit_task(dict(input='def',priority=7))
        expired=e.submit_task(dict(input='ghi',timeout_ms=1))
        c=e.submit_task(dict(input='abc',priority=7))
        url=f'http://127.0.0.1:{server.server_port}'+e.endpoint
        with pytest.raises(HTTPError) as err:
            urlopen(Request(url,data=b'{"input":"abc"}'),timeout=3)
        assert err.value.code==429
        sleep(.005)
        resume.set()
        for j in (held,a,b,c):
            j.result(5)
        assert isinstance(expired.exception(5),TimeoutError)
        assert order==[3,4,3,5]
        assert not e.execution_stats()['admission']['requests']
        def late(rows):
            sleep(.02)
            return original(rows)
        e.execution.pool=late
        with pytest.raises(HTTPError) as err:
            urlopen(Request(url,data=b'{"input":"abc","timeout_ms":1}'),timeout=3)
        assert err.value.code==504
    finally:
        resume.set()
        server.shutdown()
        thread.join()
        server.server_close()
        e.close()
