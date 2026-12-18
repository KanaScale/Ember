"""Single-deployment service checks. The normal C64 LOAD runs in a fresh process."""
from experiments.service_stages import mixed
from experiments.startup_fairness import RUNS, clock, read


def p12(engine):
    engine.tokenizer.eos_token_id = None
    prompt = 'Tell a short story about astronomy.'
    opts = dict(temperature=.8, top_k=37, top_p=.92, seed=73)
    ref = engine.generate(prompt,24,sampling_backend='cpu',**opts)
    start = clock()
    gpu = engine.generate(prompt,24,sampling_backend='gpu',**opts)
    elapsed = (clock()-start)/1e9
    assert ref['token_ids']==gpu['token_ids']
    result = mixed(engine)
    old = read(RUNS/'service-20261217/native-p11r-service/service.json')['result']['mixed']
    assert result['rows']==old['rows'] and result['bytes']==128*(7*4*8+4)
    return dict(mixed=result, first_device_24=elapsed, top_k_p=gpu['token_ids'])


def priority_probe(engine):
    import json
    from http.client import HTTPConnection
    from http.server import ThreadingHTTPServer
    from threading import Thread
    from ember.cli import _make_handler
    engine.tokenizer.eos_token_id = None
    prompt = 'Give the next three numbers. 1, 2, 3,'
    ref = engine.generate(prompt,16)['token_ids']
    levels = [0,4,1,4,0,3,2,1]
    seen = []
    server = ThreadingHTTPServer(('127.0.0.1',0),_make_handler(engine))
    thread = Thread(target=server.serve_forever,daemon=True)
    thread.start()
    def sink(i):
        class First:
            def put(self, ids):
                if len(ids)==1:
                    seen.append(i)
        return First()
    try:
        pending = engine.submit_many([prompt]*8,32,priority=levels,stream_sinks=[sink(i) for i in range(8)])
        conn = HTTPConnection(*server.server_address,timeout=15)
        conn.request('POST','/v1/completions',json.dumps(dict(prompt=prompt,max_tokens=8,priority=255)))
        r = conn.getresponse()
        assert r.status==429 and b'budget' in r.read()
        conn.close()
        assert all(f.result(30)['token_ids'][:16]==ref for f in pending)
        assert seen==sorted(range(8),key=lambda i:-levels[i]),seen
        try:
            engine.submit_token_ids([[1]*2048]*3,1)
        except BlockingIOError:
            pass
        else:
            raise AssertionError('token limit not enforced')
        assert engine.generate(prompt,16,priority=1)['token_ids']==ref
        stats = engine.execution_stats()['admission']
        assert stats['rejected']==4 and not stats['requests'] and not stats['tokens']
        return dict(order=seen,stats=stats,status=r.status)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def p13(engine):
    return dict(priority=priority_probe(engine),**p12(engine))


ADAPTERS = {key: RUNS/'service-20261217'/('lora-'+key) for key in ('left','right')}


def prepare_adapters():
    """Offline rank-2 fixtures from the existing controlled attention factors."""
    from experiments.feature_validation import OUT, PREV, write
    from ember.weights.lora import prepare
    from safetensors.torch import load_file,save_file
    original = load_file(str(OUT/'rank2/adapter_model.safetensors'))
    for key,sign in (('left',1),('right',-1)):
        raw = ADAPTERS[key].with_name('peft-'+key)
        raw.mkdir()
        write(raw/'adapter_config.json',dict(peft_type='LORA',r=2,lora_alpha=32,bias='none'))
        save_file({k:(v*sign if 'lora_B' in k else v) for k,v in original.items()},
                  raw/'adapter_model.safetensors')
        print(prepare(read(PREV/'config.json')['model'],raw,ADAPTERS[key]))


def adapter_probe(engine):
    from experiments.feature_validation import PREV
    prompt = read(PREV/'prompts.json')[0]
    aliases = (None,None,'left','left','left','right','right','right')
    engine.tokenizer.eos_token_id = None
    start = clock()
    single = {key:engine.generate(prompt,16,adapter=key)['token_ids'] for key in (None,*ADAPTERS)}
    first = (clock()-start)/1e9
    assert len(set(map(tuple,single.values())))==3,single
    def prime():
        engine.trim_kv_cache()
        for alias in (None,*ADAPTERS):
            engine.generate(prompt,1,adapter=alias)

    def scored(keys, *, warm=True):
        if warm:
            prime()
        else:
            engine.trim_kv_cache()
        group = [engine.submit_generation(prompt,16,adapter=k,logprobs=3) for k in keys]
        return [f.result(45) for f in group]
    # Cold duplicate prompts have one prefix producer per namespace. Prime each
    # namespace independently before comparing the eight final-token rows.
    engine.trim_kv_cache()
    left = engine.generate(prompt,16,adapter='left',logprobs=3)
    reference = {key:scored([key]*8) for key in (None,*ADAPTERS)}
    cold_left = scored(['left']*8,warm=False)
    boundary = [left['logprobs'][12],cold_left[2]['logprobs'][12]]
    print('at token 13',boundary,flush=True)
    for k,group in reference.items():
        print('single vs C8', k, single[k],[(r['token_ids'][12],r['logprobs'][12]['logprob']) for r in group],flush=True)
    trial = scored(aliases)
    for row,(alias,actual) in enumerate(zip(aliases,trial)):
        ref = reference[alias][row]
        assert ref['token_ids']==actual['token_ids'],(row,alias,ref['token_ids'],actual['token_ids'])
        assert ref['logprobs']==actual['logprobs'],(row,alias,'top scores differ')
    print('all 128 matched same-row token ids and top-3 scores',flush=True)
    # Same cold producer positions and sharing pattern, vary only the factors
    # used by the worker. Keep all cache keys identical and trim between cases.
    reverse = tuple(reversed(aliases))
    cold = scored(reverse,warm=False)
    rpc = engine._rpc
    cold_refs = {}
    for alias in (None,*ADAPTERS):
        def uniform(op,**kw):
            if op=='sample_batch':
                # Keep the target adapter's low-rank GEMM spans (M) identical.
                # Replace only the other adapter's updates by the base projection.
                if kw.get('adapters'):
                    kw['adapters'] = tuple(k if k==alias else None for k in kw['adapters'])
            return rpc(op,**kw)
        engine._rpc = uniform
        try:
            cold_refs[alias] = scored(reverse,warm=False)
        finally:
            del engine._rpc
    print('cold row 0 vs isolated',cold[0]['logprobs'][0],cold_refs['right'][0]['logprobs'][0],flush=True)
    for i,alias in enumerate(reverse):
        r = cold_refs[alias][i]
        assert cold[i]['token_ids']==r['token_ids'],(i,alias,cold[i]['token_ids'],r['token_ids'])
        assert cold[i]['logprobs']==r['logprobs'],(i,alias,cold[i]['logprobs'][0],r['logprobs'][0])
    print('cold mixed producer scores matched',flush=True)
    engine.trim_kv_cache()
    try:
        engine.submit_generation(prompt,adapter='does-not-exist')
    except ValueError:
        pass
    else:
        raise AssertionError('unknown adapter accepted')

    def cohort(keys, count):
        times = []
        class Sink:
            def put(self, ids):
                times.append(clock())
        futures = engine.submit_many([prompt]*8,count,adapter=keys,stream_sinks=[Sink() for _ in keys])
        rows = [f.result(120)['token_ids'] for f in futures]
        assert len(times)==count*8
        print('cohort',count,[(k,rows[keys.index(k)][:16]) for k in dict.fromkeys(keys)],flush=True)
        assert all(len(r)==count for r in rows)
        if count==16:
            return rows
        begin,end = times[64*8-1], times[192*8-1]
        return dict(begin=begin,end=end,concurrency=8,tokens=1024,tps=1024e9/(end-begin),rows=rows)

    base = (None,)*8
    cohort(base,16)
    prime()
    plain = cohort(base,256)
    engine.trim_kv_cache()
    cold_ids = cohort(reverse,16)
    assert cold_ids == [r['token_ids'] for r in cold]
    prime()
    trace = []
    rpc = engine._rpc
    def observed(op,**kw):
        if 'plan' in kw and kw.get('adapters'):
            trace.append(kw['adapters'])
        return rpc(op,**kw)
    engine._rpc = observed
    try:
        active = cohort(aliases,256)
    finally:
        del engine._rpc
    assert sum(row==aliases for row in trace)>=192
    base_matches = [i for i,k in enumerate(aliases) if k is None and active['rows'][i]==plain['rows'][i]]
    print('base matches',base_matches,flush=True)
    for i,k in enumerate(aliases):
        assert active['rows'][i][:16]==reference[k][i]['token_ids'],(i,k,active['rows'][i][:16],reference[k][i]['token_ids'])
    assert not engine.scheduler.preemptions
    engine.trim_kv_cache()
    assert engine.generate(prompt,16)['token_ids']==single[None]
    return dict(base=plain,adapters=active,joined=sum(row==aliases for row in trace),
                initial_three_seconds=first,reference=[reference[k] for k in (None,*ADAPTERS)],
                mixed_scores=trial,base_matches=base_matches,cold=cold,
                cold_reference=[cold_refs[k][i] for i,k in enumerate(reverse)],
                single=[single[k] for k in (None,*ADAPTERS)], boundary=boundary,
                plans=[r['stages']['adapters'] for r in engine.rank_startup])


def p14(engine):
    return dict(lora=adapter_probe(engine),**p13(engine))
