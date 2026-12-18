"""Controlled service workloads. All intervals use h20's monotonic clock."""
from pathlib import Path
import sys

from experiments.feature_validation import PREV
from experiments.service_stages import mixed
from experiments.startup_fairness import RUNS, clock, read, write

ROOT = RUNS/'service-20261217'


def cohort(engine, prompt, options):
    """Measure publication of steps 65..192 for each of eight fixed requests."""
    ids = engine.tokenizer.encode(prompt,add_special_tokens=True)
    ticks,traffic = [],[]
    class Stream:
        def put(self,tokens):
            ticks.append((len(tokens),clock()))
    def submit(length):
        jobs = [engine.submit_generation(ids,length,sink=Stream(),**opts) for opts in options]
        return [f.result(120) for f in jobs]
    engine.trim_kv_cache()
    engine.generate(ids,1)
    submit(16)
    ticks.clear()
    original = engine._rpc
    def trace(op,**kw):
        reply = original(op,**kw)
        if op=='sample_batch':
            masks = sum(len(d[7][1]) for _,d in kw.get('draws',()) if d[7] is not None)
            traffic.append((clock(),sum(len(r.get('scores',b'')) for r in reply),masks))
        return reply
    engine._rpc = trace
    try:
        answers = submit(256)
    finally:
        del engine._rpc
    rows = [r['token_ids'] for r in answers]
    assert len(rows)==8 and all(len(r)==256 for r in rows) and len(ticks)==2048
    assert all(ticks[i*8-1][0]==i for i in range(64,193))
    begin,end = ticks[511][1],ticks[1535][1]
    return dict(begin=begin,end=end,tokens=1024,concurrency=8,rows=rows,tps=1024e9/(end-begin),
                bytes=sum(b for t,b,_ in traffic if begin<t<=end),
                mask_bytes=sum(m for t,_,m in traffic if begin<t<=end)),answers


def logprobs(engine,control):
    prompt = 'The series of numbers begins with 1, 2, 3,'
    opts = dict(logprobs=3,seed=31)
    result,answers = cohort(engine,prompt,[opts]+[{}]*7)
    result['details'] = answers[0]['logprobs']
    assert len(result['details'])==256
    other = dict(logprobs=4,temperature=.8,top_k=37,top_p=.92,seed=73)
    result['random'] = engine.generate(prompt,24,**other)['logprobs']
    return result


def compare_logs(a,b):
    error = 0.
    for x,y in zip(a,b,strict=True):
        for p,q in zip([x,*x['top_logprobs']],[y,*y['top_logprobs']],strict=True):
            assert p['token_id']==q['token_id']
            error = max(error,abs(p['logprob']-q['logprob']))
    assert error<1e-5
    return error


def p17(engine,control):
    engine._score_graph = not control
    a = mixed(engine)
    assert a['rows']==read(ROOT/'native-p14f-service/service.json')['result']['mixed']['rows']
    b = logprobs(engine,control)
    return dict(mixed=a,logs=b)


def p18(engine,control):
    from experiments.service_stages import p6
    # Verify complete JSON, EBNF, regex and tool responses on the active backend.
    cases = p6(engine)
    opts = dict(regex='[0-9]{256}',sampling_backend='cpu' if control else 'gpu')
    arm,answers = cohort(engine,'Write digits of pi without spaces.',[opts]+[{}]*7)
    assert answers[0]['text'].isdigit() and len(answers[0]['text'])==256
    arm['checked'] = [cases[k]['text'] for k in ('regex','grammar','schema','tool')]
    prompt = 'Give exactly six digits.'
    a = engine.generate(prompt,16,regex='[0-9]{6}',temperature=.7,logprobs=3,seed=4,
                        sampling_backend=opts['sampling_backend'])
    assert a['complete'] and a['text'].isdigit() and len(a['text'])==6
    arm['random'] = a['logprobs']
    return dict(grammar=arm)


def p19(engine,control):
    prompt = 'Repeat the sequence exactly: '+('red blue green '*28)+'red'
    opts = {} if control else dict(speculative_tokens=4)
    arm,answers = cohort(engine,prompt,[opts]*8)
    if not control:
        stats = [r['speculation'] for r in answers]
        assert all(s['max_verify_batch']==8 and s['gpu_lookups']>0 and s['accepted']>0 for s in stats)
        arm['stats'] = stats
        print('speculation',stats[0],flush=True)
        # Exercise different live lengths, rejected proposals and a partial final page.
        prompts = ['1, 2, 3, 4, 5, 6, 7, 8,','1, 2, 3, 4, 5, 6, 7, 8,','red blue '*10]
        limits = [11,7,16]
        def probe(options):
            engine.trim_kv_cache()
            jobs = [engine.submit_generation(p,n,**options) for p,n in zip(prompts,limits,strict=True)]
            return [f.result(60) for f in jobs]
        regular = probe({})
        speculative = probe(opts)
        assert all(x['token_ids']==y['token_ids'] for x,y in zip(regular,speculative,strict=True))
        assert any(r['speculation']['proposed']>r['speculation']['accepted'] for r in speculative)
        arm['probe'] = [r['speculation'] for r in speculative]
    return dict(spec=arm)


def main(folder,version):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    cfg = ParallelConfig(**read(folder/'config.json'))
    assert cfg.score_graph
    engine = DistributedEngine(cfg)
    try:
        write(folder/'marks.json',dict(ready=clock()))
        engine.tokenizer.eos_token_id = None
        if cfg.mode=='save':
            ids = engine.generate(read(folder/'prompts.json')[0],32)['token_ids']
            write(folder/'save.json',dict(tokens=ids))
            assert ids==read(PREV/'events.json')[0]['token_ids']
            return
        control = version.endswith('control')
        save = read(ROOT/('native-p17'+version[3]+'-save')/'engine.json')
        for rank,ref in zip(engine.rank_startup,save['rank_startup'],strict=True):
            assert rank['stages']['score_buffer']==ref['stages']['score_buffer']
        stage = {'p17':p17,'p18':p18,'p19':p19}[version[:3]]
        result = stage(engine,control)
        write(folder/'output.json',result)
        for name,arm in result.items():
            print(name,arm['tps'],arm['bytes'],flush=True)
        if not control:
            prior = read(ROOT/('native-'+version+'control-service')/'output.json')
            for name,arm in result.items():
                for i,(x,y) in enumerate(zip(arm['rows'],prior[name]['rows'],strict=True)):
                    assert x==y,(name,i,next(j for j,(a,b) in enumerate(zip(x,y)) if a!=b))
                for field in ('details','random'):
                    if field in arm:
                        arm[field+'_error'] = compare_logs(arm[field],prior[name][field])
        assert not engine.scheduler.has_work and not engine.scheduler.preemptions
        assert not (engine._sampling or engine._futures or engine._pending_decode)
        write(folder/'service.json',dict(verified=True,control=control,result=result))
    finally:
        engine.close()
        write(folder/'engine.json',engine.execution_stats())


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
