"""One paired LOAD per policy, with staggered closed-loop clients on h20."""
import argparse
import os
from datetime import datetime
from pathlib import Path
import signal

from experiments import memory_attribution as controls
from experiments.memory_attribution import kv, read, write, MIB

ROOT = kv.RUNS/'lifetime-service-20261214'
ORIGIN = kv.RUNS/'joint-decode-20261214'
LIMIT = 25*1024
STAGGER_MS = 400


def run(claim,arm):
    state = kv.verify_lease(claim,kv.GPUS)
    lease = next(r for r in state['my_allocations'] if r['id']==claim)
    if (datetime.fromisoformat(lease['end'])-datetime.fromisoformat(state['now'])).total_seconds()<480:
        raise RuntimeError('insufficient time for service timeout and cleanup')
    path = ROOT/arm
    groups = read(ORIGIN/'memory-plan.json')['binding']['kv_group_limit']
    cfg,command = controls.profile('full',False,groups)
    archive = ORIGIN/'archive-direct'
    cfg.update(archive=str(archive),decode_buckets=read(ORIGIN/'save/config.json')['decode_buckets'],
               lifetime_admission=arm!='static',guard_decode_cost=arm=='guarded',
               load_device_memory_budget_mib=LIMIT-764)
    sources = [Path(__file__),Path(__file__).with_name('mixed_profile.py'),
               ORIGIN/'memory-plan.json',ORIGIN/'save/config.json']
    sample = '39' if arm in ('guarded','unguarded') else '37'
    command['env'].update(EMBER_MIXED_PROFILE=str(path),EMBER_PROFILE_DECODE_ROWS=sample,
                          EMBER_DECODE_LIVE_KV='1')
    controls.load(path,'full',claim,groups,prepared=(cfg,command),sources=sources,
                  limit_mib=LIMIT,stagger_ms=STAGGER_MS)
    result = read(path/'summary.json')
    e = read(path/'evidence/final.json')['execution']
    assert result['stagger_ms']==STAGGER_MS and result['startup_mib']<=LIMIT
    assert not e['kv_preemptions'] and e['lifetime_admission']==cfg['lifetime_admission']
    for rank in e['rank_startup']:
        opts = rank['stages']['optimizations']
        assert rank['stages']['live_kv_buckets'] and opts['attention']=='shared-compact-tc'
        assert opts['shared_blas']['enabled'] and opts['shared_scratch']['enabled']
        assert rank['resource_memory']['attention_workspace_planned_bytes']==128*MIB
        assert not rank['capture_calls'] and not rank['cuda_capture_calls']
    hist = {int(k):v for k,v in read(path/'decode.json')['histogram'].items()}
    replay = e['rank_final'][0]['graph_replay_buckets']
    assert all(r['graph_replay_buckets']==replay and not r['eager_batch_sizes'] for r in e['rank_final'])
    live = sum(n*c for n,c in hist.items())
    assert sum(hist.values())==sum(replay.values())
    assert live+e['rank_final'][0]['mixed_forward_decode_rows']==128*1023+5*31
    report = dict(archive_sha256=kv.digest(archive/'complete.json'),extra=e['lifetime_admissions'],
                  cost_deferrals=e['decode_cost_deferrals'],boundaries=e['decode_cost_boundaries'],
                  deferrals=e['admission_deferrals'],preemptions=e['kv_preemptions'],
                  peak=max(hist),above37=sum(v for n,v in hist.items() if n>37),
                  steps=sum(hist.values()),useful_rows=live,replays=replay,
                  padding=sum(int(n)*c for n,c in replay.items())-live)
    write(path/'buckets.json',report)
    print(report,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('claim')
    parser.add_argument('arm',choices=['static','lifetime','guarded','unguarded'])
    args = parser.parse_args()
    kv.GPUS = list(map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(',')))
    assert kv.GPUS==[4,5,6,7] and os.sched_getaffinity(0)==set(range(90,180))
    def stop(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGALRM,signal.SIGHUP):
        signal.signal(sig,stop)
    signal.alarm(360)
    run(args.claim,args.arm)
