"""One feature check per construction stage. Latency and C64 use a separate fresh process."""
from pathlib import Path
import sys

from experiments.startup_fairness import clock, read, write


def p4(engine):
    return engine.generate('Give the next three numbers. 1, 2, 3,',32)


def p5(engine):
    prompt = 'Give the next three numbers. 1, 2, 3,'
    greedy = engine.generate(prompt,8)
    result = engine.generate(prompt,8,temperature=0,logprobs=3)
    assert result['token_ids']==greedy['token_ids']
    assert all(t['token_id']==t['top_logprobs'][0]['token_id'] for t in result['logprobs'])
    params = dict(seed=42,temperature=.75,top_p=.94,top_k=16,logprobs=2)
    a,b = [engine.submit_generation(prompt,8,**params) for _ in range(2)]
    a,b = a.result(),b.result()
    assert a['token_ids']==b['token_ids'] and len(a['logprobs'])==8
    stop = engine.generate(prompt,8,stop_token_ids=[greedy['token_ids'][0]])
    assert stop['finish_reason']=='stop' and len(stop['token_ids'])==1
    return dict(greedy=greedy,scored=result,sampled=a,stop=stop)


def p6(engine):
    import json
    simple = engine.generate('Answer yes or no: Is water wet?',10,regex='(yes|no)')
    assert simple['complete'] and simple['text'] in ('yes','no')
    grammar = engine.generate('Give a number.',8,grammar='root ::= [0-9] [0-9]')
    assert grammar['complete'] and len(grammar['text'])==2 and grammar['text'].isdigit()
    schema = dict(type='object',properties=dict(city=dict(enum=['Paris','Berlin'])),
                  required=['city'],additionalProperties=False)
    obj = engine.generate('Return the capital of France.',32,json_schema=schema)
    assert obj['complete'] and json.loads(obj['text'])['city'] in ('Paris','Berlin')
    tools = [dict(type='function',function=dict(name='weather',parameters=schema))]
    tool = engine.generate('Look up the weather in Paris.',48,tools=tools)
    assert tool['tool_calls'][0]['function']['name']=='weather'
    return dict(regex=simple,grammar=grammar,schema=obj,tool=tool)


DRAFT = Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'


def p7(engine):
    from ember.scheduling.speculation import DraftModel
    prompt = 'Repeat the sequence exactly: red blue green red blue green red blue green red blue green red'
    plain = engine.generate(prompt,16)
    lookup = engine.generate(prompt,16,speculative_tokens=4)
    draft = DraftModel(DRAFT)
    small = engine.generate(prompt,16,draft_model=draft,speculative_tokens=4)
    assert lookup['token_ids']==plain['token_ids']==small['token_ids']
    assert lookup['speculation']['accepted'] and small['speculation']['verifications']
    return dict(plain=plain,lookup=lookup,small=small)


def p8(engine):
    assert engine.config.attention=='flashinfer'
    prompt = '1, 2, 3, 4, 5, 6, 7, 8,'
    normal = engine.generate(prompt,10)
    verified = engine.generate(prompt,10,speculative_tokens=3)
    assert normal['token_ids']==verified['token_ids']
    stats = verified['speculation']
    assert stats['accepted'] < stats['proposed']
    return dict(backend=engine.config.attention,profile=engine.attention_profile,
                greedy=normal,verified=verified)


def p9(engine):
    from ember.cli import _make_handler
    from http.server import ThreadingHTTPServer
    from threading import Thread
    import http.client
    import json
    server = ThreadingHTTPServer(('127.0.0.1',0),_make_handler(engine))
    thread = Thread(target=server.serve_forever,daemon=True)
    thread.start()
    def call(path, data=None, status=200):
        conn = http.client.HTTPConnection(*server.server_address,timeout=120)
        try:
            conn.request('GET' if data is None else 'POST',path,json.dumps(data) if data is not None else None,
                         headers={'Content-Type':'application/json'})
            response = conn.getresponse()
            buf = response.read().decode()
            assert response.status==status,(response.status,buf)
            if path=='/metrics':
                return buf
            if data and data.get('stream'):
                lines = [line[6:] for line in buf.splitlines() if line.startswith('data: ')]
                assert lines.pop()=='[DONE]'
                return [json.loads(line) for line in lines]
            return json.loads(buf)
        finally:
            conn.close()
    try:
        model = call('/v1/models')['data'][0]['id']
        chat = '/v1/chat/completions'
        content = 'Count from one to one hundred, in numerals only.'
        request = dict(model=model,messages=[dict(role='user',content=content)],temperature=0,max_tokens=32)
        first = call(chat,request)
        first_done = clock()
        assert first['usage']['completion_tokens']==32
        stream = call(chat,dict(request,stream=True,stream_options=dict(include_usage=True)))
        assert first['usage']==stream[-1]['usage']
        text = ''.join(x['choices'][0]['delta'].get('content','') for x in stream[:-1])
        assert first['choices'][0]['message']['content']==text
        scored = call('/v1/completions',dict(model=model,prompt='Hello, my name is',max_tokens=4,logprobs=2))
        assert len(scored['choices'][0]['logprobs']['tokens'])==4
        tools = [dict(type='function',function=dict(name='ping',parameters=dict(
            type='object',properties={},additionalProperties=False)))]
        tool = call(chat,dict(request,tools=tools,tool_choice='required',max_tokens=48))
        assert tool['choices'][0]['message']['tool_calls'][0]['function']['name']=='ping'
        call(chat,dict(request,model='missing'),404)
        metrics = call('/metrics')
        assert 'ember_v1_requests_total 5\n' in metrics and 'ember_v1_errors_total 1\n' in metrics
        # Switch between greedy relay and synchronous scoring with both requests in flight.
        a = engine.submit_generation('1, 2, 3, 4, 5,',16)
        b = engine.submit_generation('A B C D E',8,top_k=1,temperature=1,logprobs=1)
        left, right = a.result(), b.result()
        assert len(right['logprobs'])==len(right['token_ids'])
        assert left['token_ids']==engine.generate('1, 2, 3, 4, 5,',16)['token_ids']
        return dict(first=first,first_done=first_done,stream_events=len(stream),scored=scored,
                    tool=tool,metrics=metrics,mixed=[left,right])
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def controls(engine):
    from concurrent.futures import CancelledError
    from http.client import HTTPConnection
    from http.server import ThreadingHTTPServer
    import json
    from queue import SimpleQueue
    from threading import Thread
    from ember.cli import _make_handler

    prompt = 'Give the next three numbers. 1, 2, 3,'
    engine.tokenizer.eos_token_id = None
    s = engine.scheduler
    initial = s.blocks.free_count
    expected = engine.generate(prompt,16)['token_ids']
    sink = SimpleQueue()
    a,b = engine.submit_many([prompt,prompt],128,stream_sinks=[sink,None])
    assert sink.get(timeout=30) == tuple(expected[:1])
    a.abort()
    assert isinstance(a.exception(30),CancelledError)
    assert b.result(30)['token_ids'][:16] == expected
    assert not engine._futures and not engine._sinks
    sampled = engine.submit_generation(prompt,128,timeout_ms=60,temperature=.7,seed=4)
    assert isinstance(sampled.exception(30),TimeoutError)
    assert not engine._sampling and not engine._deadlines

    server = ThreadingHTTPServer(('127.0.0.1',0),_make_handler(engine))
    thread = Thread(target=server.serve_forever,daemon=True)
    thread.start()
    submitted = SimpleQueue()
    original = engine.submit_generation
    def observe(*a,**kw):
        future = original(*a,**kw)
        submitted.put(future)
        return future
    engine.submit_generation = observe
    try:
        conn = HTTPConnection(*server.server_address, timeout=30)
        conn.request('POST','/v1/completions',json.dumps(dict(prompt=prompt,max_tokens=512,stream=True)))
        response = conn.getresponse()
        assert response.status == 200 and response.readline().startswith(b'data: {')
        response.close()
        conn.close()
        assert isinstance(submitted.get(timeout=5).exception(30),CancelledError)
        conn = HTTPConnection(*server.server_address,timeout=30)
        conn.request('POST','/v1/completions',json.dumps(dict(prompt=prompt,max_tokens=128,timeout_ms=20)))
        response = conn.getresponse()
        assert response.status == 504 and b'deadline' in response.read()
        conn.close()
        conn = HTTPConnection(*server.server_address,timeout=30)
        conn.request('GET','/metrics')
        metrics = conn.getresponse().read().decode()
        conn.close()
        assert 'ember_v1_disconnects_total 1\n' in metrics and 'ember_v1_timeouts_total 1\n' in metrics
    finally:
        del engine.submit_generation
        server.shutdown()
        server.server_close()
        thread.join()
    engine.trim_kv_cache()
    assert s.blocks.free_count == initial and not s.has_work and not any(s.blocks.references)
    assert not s.blocks._owned and not s._all
    assert engine._kv_residency.mapped == engine._kv_residency.pinned
    assert not (engine._pending_decode or engine._sinks or engine._sampling or engine._futures or engine._deadlines)
    assert expected == engine.generate(prompt,16)['token_ids']
    return dict(survivor=expected,free_after_trim=initial,virtual_pages=s.blocks.capacity,metrics=metrics)


def mixed(engine):
    """One fixed C8 cohort. Count the middle 128 decode steps of 256 outputs."""
    import hashlib, json
    prompt = 'Continue this sequence of numbers: 1, 2, 3, 4,'
    ids = engine.tokenizer.encode(prompt,add_special_tokens=True)
    # Exercise a different first choice even on a near-deterministic counting prompt.
    bias = {engine.generate(ids,1)['token_ids'][0]: -100}
    def cohort(length):
        scored = engine.submit_generation(ids,length,temperature=.8,seed=31,logit_bias=bias)
        greedy = engine.submit_token_ids([ids]*7,length)
        rows = [f.result(180)['token_ids'] for f in [scored,*greedy]]
        assert len(set(tuple(r) for r in rows[1:])) == 1 and all(len(r)==length for r in rows)
        return rows
    warm = cohort(16)
    assert warm[1] == engine.generate(ids,16)['token_ids']
    assert warm[0] != warm[1]
    rpc, steps = engine._rpc, []
    def trace(op, **kwargs):
        replies = rpc(op, **kwargs)
        if op=='sample_batch' and 'plan' in kwargs:
            steps.append((clock(),len(kwargs['plan'].tasks),sum(len(r['scores']) for r in replies)))
        return replies
    engine._rpc = trace
    try:
        rows = cohort(256)
    finally:
        del engine._rpc
    assert rows[0][:16]==warm[0] and rows[1][:16]==warm[1]
    assert len(steps) >= 192 and all(s[1]==8 for s in steps[63:192])
    start,end = steps[63][0],steps[191][0]
    assert not engine.scheduler.preemptions
    return dict(begin=start,end=end,bytes=sum(s[2] for s in steps[64:192]),tokens=1024,
                concurrency=8,tps=1024e9/(end-start),preemptions=engine.scheduler.preemptions,
                output=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),rows=rows)


def p10(engine):
    return dict(controls=controls(engine), mixed=mixed(engine))


def p11(engine):
    result = p10(engine)
    baseline = read(Path(__file__).parent/'runs/service-20261217/native-p10d-service/service.json')
    ref = baseline['result']['mixed']
    assert result['mixed']['rows'] == ref['rows'] and result['mixed']['bytes'] < ref['bytes']
    # A long scored prompt enters during greedy relay, then leaves the batch first.
    from queue import SimpleQueue
    prompt = 'Give the next three numbers. 1, 2, 3,'
    long_prompt = ('An orchard has three apple trees. ' * 36) + 'How many apple trees?'
    sink = SimpleQueue()
    greedy = engine.submit_generation(prompt,32,sink=sink)
    sink.get(timeout=30)
    scored = engine.submit_generation(long_prompt,6,logprobs=2)
    answer = scored.result(30)
    survivor = greedy.result(30)
    assert survivor['token_ids'] == engine.generate(prompt,32)['token_ids']
    assert answer['token_ids'] == engine.generate(long_prompt,6)['token_ids']
    assert len(answer['logprobs']) == 6
    result['transition'] = dict(greedy=survivor['token_ids'],scored=answer['token_ids'])
    sinks = [SimpleQueue() for _ in range(8)]
    batch = engine.submit_many([prompt]*8, 128, stream_sinks=sinks, timeout_ms=80)
    assert all(isinstance(f.exception(30),TimeoutError) for f in batch)
    assert all(not s.empty() for s in sinks)
    assert not engine._futures and not engine._deadlines and not engine.scheduler.has_work
    result['expired_together'] = len(batch)
    return result


def main(folder, version):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    cfg = read(folder/'config.json')
    if version.startswith('p8'):
        cfg['attention']='auto'
    adapters = None
    if version.startswith('p14'):
        from experiments.service_extensions import ADAPTERS
        adapters = ADAPTERS
    engine = DistributedEngine(ParallelConfig(**cfg),lora_adapters=adapters)
    try:
        start = clock()
        write(folder/'marks.json',dict(ready=start))
        snapshots = [engine.startup_stages['imports']['ready']] + [
            r['stages']['imports']['ready'] for r in engine.rank_startup]
        optional = ('ember.scheduling.sampling','ember.scheduling.constraints','ember.execution.score_rows',
                    'ember.scheduling.speculation','ember.serving','xgrammar','jsonschema',
                    'ember.models.weight_only','ember.vision','ember.execution.device_sampling')
        if adapters:
            assert all('ember.weights.batched_lora' in s['loaded'] for s in snapshots[1:])
        else:
            optional += ('ember.weights.lora','ember.weights.batched_lora')
        assert not [(i,n) for i,s in enumerate(snapshots) for n in s['loaded'] if n in optional],snapshots
        stage = version.rstrip('abcdefghijklmnopqrstuvwxyz')
        if int(stage[1:]) >= 12:
            from experiments import service_extensions
            result = getattr(service_extensions,stage)(engine)
        else:
            result = globals()[stage](engine)
        write(folder/'service.json',dict(verified=True,result=result,imports=snapshots,
                                         elapsed=(clock()-start)/1e9))
        print(version, 'verified', [s['count'] for s in snapshots],flush=True)
    finally:
        engine.close()
        write(folder/'engine.json',engine.execution_stats())


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
