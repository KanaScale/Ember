"""Matched, diagnostic-only LOADs. No changes to the server or the scheduling policy."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
from time import perf_counter_ns as clock


def serve():
    from benchmarks.ember_server import main
    from ember.scheduling.scheduler import Scheduler
    path = Path(sys.argv[sys.argv.index('--config')+1]).with_name('steps.json')
    plan,admit,evict = Scheduler.plan_iteration,Scheduler._admit,Scheduler._evict_prefix
    rows,ids = [],{}
    counter = {}

    def timed(fn,key):
        def measure(self,*args):
            start = clock()
            result = fn(self,*args)
            counter[key] += clock()-start
            return result
        return measure

    def step(self,**kwargs):
        counter.update(admit_ns=0,evict_ns=0)
        prefix = self.prefix
        groups,dropped = prefix.reclaimed_groups,prefix.evictions
        start = clock()
        it = plan(self,**kwargs)
        elapsed = clock()-start
        rows.append(dict(start=start,plan_ns=elapsed,**counter,groups=prefix.reclaimed_groups-groups,
            dropped=prefix.evictions-dropped,decode=len(it.decode.tasks),
            chunks=[len(c.token_ids) for c in it.prefills],
            ids=[ids.setdefault(c.request_id,len(ids)) for c in it.prefills],
            first=sum(c.sample for c in it.prefills)))
        return it

    Scheduler._admit = timed(admit,'admit_ns')
    Scheduler._evict_prefix = timed(evict,'evict_ns')
    Scheduler.plan_iteration = step
    try:
        main()
    finally:
        path.write_text(json.dumps(rows,separators=(',',':')))


def run(claim,arm,light=False):
    from experiments import memory_attribution as controls, external_startup as bench
    from experiments.lifetime_service import ORIGIN, LIMIT, STAGGER_MS
    from experiments.memory_attribution import kv, read, write
    kv.GPUS = list(map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(',')))
    assert kv.GPUS==[4,5,6,7] and os.sched_getaffinity(0)==set(range(90,180))
    state = kv.verify_lease(claim,kv.GPUS)
    lease = next(r for r in state['my_allocations'] if r['id']==claim)
    if (datetime.fromisoformat(lease['end'])-datetime.fromisoformat(state['now'])).total_seconds()<480:
        raise RuntimeError('insufficient time for service timeout and cleanup')
    root = kv.RUNS/'mixed-cost-20261214'
    if light:
        root = root/'light'
        root.mkdir(exist_ok=True)
    path = root/arm
    groups = read(ORIGIN/'memory-plan.json')['binding']['kv_group_limit']
    cfg,command = controls.profile('full',False,groups)
    cfg.update(archive=str(ORIGIN/'archive-direct'),decode_buckets=read(ORIGIN/'save/config.json')['decode_buckets'],
               lifetime_admission=arm=='guarded',guard_decode_cost=arm=='guarded',
               load_device_memory_budget_mib=LIMIT-764)
    ref = kv.RUNS/'lifetime-service-20261214'/('reverse/static' if arm=='static' else 'guarded')
    assert cfg==read(ref/'config.json') and STAGGER_MS==read(ref/'summary.json')['stagger_ms']
    env = command['env']
    env.pop('EMBER_PROFILE_DECODE_ROWS',None)
    env.update(EMBER_MIXED_PROFILE=str(path),EMBER_DECODE_LIVE_KV='1')
    if light:
        env.pop('EMBER_TURNOVER_EVENTS',None)
    else:
        env['EMBER_TURNOVER_EVENTS']='device'
    sources = [Path(__file__).with_name(f+'.py').resolve()
               for f in ('mixed_cost','mixed_profile','tp_turnover','lifetime_service')]
    setup = bench.setup
    def diagnostic(a,folder,port):
        cmd,env,archive,ext = setup(a,folder,port)
        index = cmd.index('benchmarks.ember_server')
        cmd[index:index+1] = ['experiments.mixed_cost','serve']
        write(folder/'command.json',dict(read(folder/'command.json'),argv=cmd))
        return cmd,env,archive,ext
    bench.setup = diagnostic
    try:
        controls.load(path,'full',claim,groups,prepared=(cfg,command),sources=sources,
                      limit_mib=LIMIT,stagger_ms=STAGGER_MS)
    finally:
        bench.setup = setup
    e = read(path/'evidence/final.json')['execution']
    assert not e['kv_preemptions'] and e['lifetime_admission']==cfg['lifetime_admission']
    steps = [s for s in read(path/'steps.json') if s['chunks'] or s['decode']]
    for i,r in enumerate(e['rank_final']):
        events = read(path/f'rank-{i}.json')
        assert len(events)==len(steps)==r['worker_preparation']['commands']
        assert all((t['rows']==s['decode']+sum(s['chunks'])) for t,s in zip(events,steps))
        assert sum(t['kind']=='mixed' for t in events)==r['mixed_forward_batches']
    print(arm,len(steps),r['mixed_forward_batches'],e['lifetime_admissions'],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['serve']:
        del sys.argv[1]
        serve()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument('claim')
        parser.add_argument('arm',choices=['static','guarded'])
        parser.add_argument('--light',action='store_true',help='Stage boundaries only, without per-operator events')
        args = parser.parse_args()
        def stop(*_):
            raise KeyboardInterrupt
        for sig in (signal.SIGTERM,signal.SIGALRM,signal.SIGHUP):
            signal.signal(sig,stop)
        signal.alarm(360)
        run(args.claim,args.arm,args.light)
