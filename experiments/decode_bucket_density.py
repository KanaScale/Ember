"""Matched TP4 LOAD. Run once per arm in the h20 checkout."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import signal

from experiments import memory_attribution as controls
from experiments import plan_decode_buckets as planner
from experiments.memory_attribution import kv, read, write, MIB
from ember.execution.decode_buckets import DecodeBuckets


def gemm_layout(claim, action, root, cfg, command, sources):
    from experiments import gemm_buckets, decode_curve
    prior = kv.RUNS/'decode-step4-20261213'
    archive = prior/'archive-step4'
    history = prior/'candidate/evidence/final.json'
    spec,selection = root/'probes.json',root/'selection.json'
    sources.extend([Path(gemm_buckets.__file__),Path(planner.__file__),spec,history,
                    kv.ROOT/'ember/execution/live_kv.py',archive/'complete.json'])
    if action!='save':
        command['env']['EMBER_DECODE_LIVE_KV']='1'
    if action=='calibrate':
        assert not spec.exists() and not selection.exists()
        data = gemm_buckets.probes(history,archive)
        assert data['pairs'] and data['profile']['kv_groups']==cfg['load_kv_groups']
        write(spec,data)
        cfg.update(decode_buckets='step4',archive=str(archive),
                   load_device_memory_budget_mib=36*1024-764,load_kv_groups=513)
        command['argv'] = read(controls.SAVE/'command.json')['argv']
        argv = command['argv']
        argv[argv.index('experiments.runtime_startup_pipeline_gpu')]='experiments.decode_curve'
        sources.extend([Path(decode_curve.__file__),Path(__file__).with_name('decode_diagnosis.py'),
                        controls.PROFILE/'evidence/tokens.json',kv.FIXTURE/'prepared/long_c64.jsonl'])
        controls.run_child(root/action,claim,cfg,command,sources)
        result = gemm_buckets.select(data,read(root/action/'events.json'))
        write(selection,result)
        print('GEMM',result,flush=True)
        return
    sources.extend([selection,root/'calibrate/events.json'])
    if action=='baseline':
        cfg.update(decode_buckets='step4',archive=str(archive))
    else:
        cfg.update(decode_buckets=read(selection)['decode_buckets'],archive=str(root/'archive-gemm'))


def direct_layout(claim, action, root, cfg, command, sources, groups, budget, forecast=False, schema=False):
    from experiments import gemm_probe, gemm_buckets
    probe = root/'probe'
    history = kv.RUNS/'decode-b36-20261213/baseline/evidence/final.json'
    sources.extend([Path(m.__file__) for m in (gemm_probe,gemm_buckets,planner)])
    sources.append(kv.ROOT/'ember/execution/live_kv.py')
    if forecast:
        sources.append(Path(__file__).with_name('decode_forecast.py'))
    if action=='baseline' and not schema:
        if forecast:
            old = kv.RUNS/'gemm-probe-20261214'
            sources.append(old/'probe/selection.json')
            cfg.update(archive=str(old/'archive-direct'),
                       decode_buckets=read(old/'probe/selection.json')['decode_buckets'])
        else:
            old = kv.RUNS/'decode-gemm-20261214'
            sources.append(old/'selection.json')
            cfg.update(archive=str(old/'archive-gemm'),decode_buckets=read(old/'selection.json')['decode_buckets'])
    else:
        cfg['archive'] = str(root/'archive-direct')
        if action=='save':
            # Isolate the short-lived CUDA context from Foundry's allocation region.
            argv = [command['argv'][0],'-B','-m','experiments.gemm_probe',None,None]
            setup = dict(cfg,budget_mib=budget)
            if forecast:
                setup['workload'] = dict(requests=128,concurrency=64,lengths=[[2048,1024]],
                                         runtime_reserve_mib=2048)
            else:
                setup['history'] = str(history)
                sources.append(history)
            cost = controls.run_process(probe,claim,setup,dict(command,argv=argv),sources)
            write(probe/'cost.json',cost)
        sources.extend([probe/'selection.json',probe/'samples.json'])
        selection = read(probe/'selection.json')
        if not forecast:
            assert selection['profile']['kv_groups']==groups
        cfg['decode_buckets'] = selection['decode_buckets']
        print('DIRECT',cfg['decode_buckets'],flush=True)
    if action!='save':
        command['env']['EMBER_DECODE_LIVE_KV']='1'


def save_joint(claim,root,cfg,command,sources,memory,mean_ttft_ms):
    from experiments import joint_decode, non_kv_prediction
    inputs = [*sources,root/'memory-plan.json',root/'save/timing.json']
    result = joint_decode.optimize(root,cfg,memory,workers=6,mean_ttft_ms=mean_ttft_ms)
    winner = result['winner']
    print('JOINT',result['reference'],winner,flush=True)
    archive = Path(cfg['archive'])
    if winner['decode_buckets']!=cfg['decode_buckets']:
        archive = root/'archive-joint'
        final = dict(cfg,archive=str(archive),decode_buckets=winner['decode_buckets'])
        controls.save(root/'save-joint',archive.name,claim,prepared=(final,command),sources=inputs)
        memory = non_kv_prediction.predict(archive,memory['binding']['device_budget_bytes'],
                                           bytes_per_node=memory['bytes_per_node'])
    if winner['kv_groups']>memory['binding']['kv_group_limit']:
        raise ValueError('selected layout exceeds the final SAVE capacity prediction')
    write(root/'joint.json',dict(result,archive=str(archive),final_memory=memory))


def run(claim, action, root, *, step4=False, auto=False, live_kv=False, gemm=False, direct=False,
        forecast=False, schema=False, joint=False, mean_ttft_ms=None):
    # Cover the entire per-action watchdog plus service teardown. A claim
    # may expire on the hour when a different reservation starts.
    state = kv.verify_lease(claim,kv.GPUS)
    lease = next(a for a in state['my_allocations'] if a['id']==claim)
    remaining = datetime.fromisoformat(lease['end'])-datetime.fromisoformat(state['now'])
    timeout = 300 if action in ('baseline','candidate') else 540
    if remaining.total_seconds()<timeout+120:
        raise RuntimeError('GPU allocation too short for action timeout and cleanup')
    signal.alarm(timeout)
    if action=='calibrate' and not gemm:
        raise ValueError('calibrate requires --gemm')
    saving = action == 'save'
    groups, limit = (321, 28*1024) if auto else (217, 25*1024)
    if live_kv:
        groups,limit = 235,26*1024
    schema = schema or joint
    forecast = forecast or schema
    automatic = schema and action==('baseline' if joint else 'candidate')
    if forecast:
        groups = 0 if saving or automatic else read(root/'probe/selection.json')['profile']['kv_groups']
    if joint and not saving:
        paired = read(root/'joint.json')
        if not automatic:
            groups = paired['winner']['kv_groups']
    cfg, command = controls.profile('full', saving, groups)
    path = root/action
    sources = [Path(__file__), Path(__file__).with_name('mixed_profile.py')]
    if joint:
        sources.append(Path(__file__).with_name('joint_decode.py'))
        if not saving:
            sources.extend([root/'joint.json',root/'save/timing.json'])
    if schema:
        from experiments import non_kv_prediction
        sources.append(Path(non_kv_prediction.__file__))
        plan = root/'memory-plan.json'
        if not saving:
            sources.append(plan)
    if auto:
        selection = root/'selection.json'
        if saving:
            prior = kv.FIXTURE/'b28/long_c64/ember/load-evidence/final.json'
            result = planner.plan(prior, cost_mib=4, budget_mib=limit-764)
            assert result['kv_groups']==groups and result['max_batch']==cfg['max_batch']
            assert result['world_size']==cfg['world_size'] and not selection.exists()
            write(selection, result)
        sources.extend([Path(planner.__file__), selection])
    if direct or forecast:
        direct_layout(claim,action,root,cfg,command,sources,groups,limit-764,forecast,schema)
    elif gemm:
        gemm_layout(claim,action,root,cfg,command,sources)
        if action=='calibrate':
            return
    elif live_kv:
        cfg.update(decode_buckets=[1,2,4,8,16,32,40,64],archive=str(root/'archive-b40'))
        command['env']['EMBER_DECODE_LIVE_KV']=str(int(action=='candidate'))
        sources.append(kv.ROOT/'ember/execution/live_kv.py')
    elif auto and action != 'baseline':
        cfg.update(decode_buckets=read(selection)['decode_buckets'], archive=str(root/'archive-auto'))
    elif step4 and action != 'baseline':
        cfg.update(decode_buckets='step4', archive=str(root/'archive-step4'))
    elif step4 or auto or action != 'baseline':
        prior = kv.RUNS/'decode-b36-20261213' if step4 or auto else root
        cfg.update(decode_buckets=[1, 2, 4, 8, 16, 32, 36, 64], archive=str(prior/'archive-b36'))
    if saving:
        capture = command
        if joint:
            argv = command['argv'].copy()
            argv[argv.index('experiments.runtime_startup_pipeline_gpu')] = 'experiments.joint_decode'
            capture = dict(command,argv=argv)
        controls.save(path, Path(cfg['archive']).name, claim, prepared=(cfg, capture), sources=sources)
        if schema:
            # Empirical H20 / Runtime v4 residual, separate from replayed allocations.
            estimate = non_kv_prediction.refine(root,cfg,bytes_per_node=3*1024)
            write(plan,estimate)
            print('PREDICTED',estimate['binding'],'same layout',estimate['layout_matches'],flush=True)
            if joint:
                save_joint(claim,root,cfg,command,sources,estimate,mean_ttft_ms)
        return
    cfg['load_device_memory_budget_mib'] = limit - 764
    if schema:
        estimate = read(plan)
        if joint and not automatic:
            cfg.update(archive=paired['archive'],decode_buckets=paired['winner']['decode_buckets'])
            estimate = paired['final_memory']
        assert estimate['archive_sha256']==kv.digest(Path(cfg['archive'])/'complete.json')
        assert estimate['binding']['device_budget_bytes']==(limit-764)*MIB
        if automatic:
            cfg.pop('load_kv_groups',None)
    # B36 is already covered in both step4 arms. B20 dominated the remaining padding.
    probe = 39 if live_kv else 53 if auto else 20 if step4 else 36
    if joint:
        target = paired['reference' if automatic else 'winner']
        assert cfg['decode_buckets']==target['decode_buckets']
        predicted = next(t['batch']['histogram'] for t in paired['traces']
                         if t['kv_groups']==target['kv_groups'])
        probe = int(max(predicted,key=predicted.get))
    elif forecast:
        selection = estimate['selection'] if automatic else read(root/'probe/selection.json')
        predicted = selection['profile']['histogram']
        probe = int(max(predicted,key=predicted.get))
    command['env'].update(EMBER_MIXED_PROFILE=str(path), EMBER_PROFILE_DECODE_ROWS=str(probe))
    controls.load(path, 'full', claim, groups, prepared=(cfg, command), sources=sources,
                  limit_mib=limit)
    result = read(path/'summary.json')
    assert max(result['request_mib'], result['startup_mib']) <= limit
    execution = read(path/'evidence/final.json')['execution']
    assert not execution['kv_preemptions']
    for rank in execution['rank_startup']:
        opts = rank['stages']['optimizations']
        assert opts['attention'] == 'shared-compact-tc'
        assert opts['shared_blas']['enabled'] and opts['shared_scratch']['enabled']
        assert rank['resource_memory']['attention_workspace_planned_bytes'] == 128*MIB
    hist = execution['planned_batch_sizes']
    assert sum(int(n)*c for n,c in hist.items()) == 128*1023 + 5*31
    rank = execution['rank_final'][0]
    replay = rank['graph_replay_buckets']
    assert all(r['graph_replay_buckets'] == replay and not r['eager_batch_sizes']
               for r in execution['rank_final'])
    rows = sum(int(n)*c for n,c in replay.items())
    active = sum(int(n)*c for n,c in hist.items()) - rank['mixed_forward_decode_rows']
    report = dict(main_batch=max(hist, key=hist.get), replays=replay, padding=rows-active,
                  useful_rows=active, preemptions=execution['kv_preemptions'],
                  archive_sha256=kv.digest(Path(cfg['archive'])/'complete.json'))
    write(path/'buckets.json', report)
    print('BUCKETS',report,flush=True)
    table = DecodeBuckets.resolve(cfg['max_batch'],execution['rank_startup'][0]['stages']['decode_buckets']).lookup
    sample = read(path/'decode.json')
    assert sample['bucket'] == table[probe] and sample['ms'] and replay.get(str(table[probe]))
    if gemm or direct or forecast:
        assert all(r['stages']['live_kv_buckets'] for r in execution['rank_startup'])
        if table[probe]>probe:
            assert all(r['live_kv_plans'][str(table[probe])]>=sample['matches']
                       for r in execution['rank_final'])
    if live_kv:
        for r in execution['rank_final']:
            if action=='candidate':
                assert r['live_kv_plans']['40'] >= sample['matches']
            else:
                assert not r['live_kv_plans']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('claim')
    parser.add_argument('action', choices=['calibrate','save','baseline','candidate'])
    parser.add_argument('run')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--step4', action='store_true', help='Compare the B36 archive with four-row buckets')
    mode.add_argument('--auto', action='store_true', help='Compare B36 and offline selection at 28 GiB')
    mode.add_argument('--live-kv', action='store_true', help='Compare padded and live FA2 plans at B39')
    mode.add_argument('--gemm', action='store_true', help='Calibrate GEMM boundaries and compare with step4')
    mode.add_argument('--direct', action='store_true', help='Probe projections during SAVE and compare with offline GEMM selection')
    mode.add_argument('--forecast', action='store_true', help='Use only deployment settings and request lengths for SAVE')
    mode.add_argument('--schema', action='store_true', help='Refine capacity from SAVE and compare to automatic LOAD binding')
    mode.add_argument('--joint', action='store_true', help='Maximize predicted steady throughput over KV groups and decode layouts')
    parser.add_argument('--mean-ttft-ms', metavar='auto|MS',
                        help='During joint SAVE maximize full-batch throughput under the reference or absolute mean TTFT')
    args = parser.parse_args()
    if args.mean_ttft_ms is not None and (not args.joint or args.action!='save'):
        parser.error('--mean-ttft-ms requires --joint and save')
    assert Path.cwd() == kv.ROOT and Path(args.run).name == args.run
    kv.GPUS = list(map(int, os.environ['CUDA_VISIBLE_DEVICES'].split(',')))
    assert kv.GPUS == [4,5,6,7] and os.sched_getaffinity(0) == set(range(90,180))
    def stop(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, signal.SIGALRM, signal.SIGHUP):
        signal.signal(sig, stop)
    signal.alarm(540)
    run(args.claim, args.action, kv.RUNS/args.run, step4=args.step4, auto=args.auto,
        live_kv=args.live_kv, gemm=args.gemm, direct=args.direct, forecast=args.forecast,
        schema=args.schema, joint=args.joint, mean_ttft_ms=args.mean_ttft_ms)
