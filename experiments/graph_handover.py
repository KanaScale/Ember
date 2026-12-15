"""Paired P0-4 LOAD on the same packed root transfer plan."""
from pathlib import Path
import signal
import sys

from experiments import native_load as base
from experiments.startup_fairness import ROOT, RUNS, read, write

OUT = RUNS / 'graph-handover-20261215'
PLANS = RUNS / 'prefill-bind-20261215'
PREPARE = base.prepare
ARMS = {'D': '0', 'E': '1', 'F': '0'}


def prepare(folder, arm, lease):
    cmd, env, archive, files, ref, spec = PREPARE(folder, arm, lease)
    receipt = read(folder/'command.json')
    flags = receipt['env']
    if OUT == PLANS:
        flags['EMBER_SAVED_PREFILL_PLANS'] = '1' if folder.name[0] == 'F' else '0'
    else:
        flags['EMBER_EARLY_GRAPH_BUILD'] = ARMS[folder.name[0]]
    if 'probe' in folder.name:
        flags['EMBER_PREFILL_KV_CHECK'] = str(folder)
    env.update(flags)
    write(folder/'command.json', receipt)
    files.extend([Path(__file__).resolve(), ROOT/'experiments/startup_prime.py'])
    return cmd, env, archive, files, ref, spec


def verify(folder):
    active = ARMS[folder.name[0]] == '1'
    for item in read(folder/'engine.json')['rank_startup']:
        g, s = item['graph_materialize'], item['stages']
        assert active == ('early_build_cursor' in g)
        if OUT == PLANS:
            saved = folder.name[0] == 'F'
            assert s['prefill_plan_source'] == ('archive' if saved else 'online')
            assert s['prefill_plan_calls'] == (22 if saved else 66)
        submit = g['restore_submit_monotonic']
        assert s['communication_monotonic'] <= s['prefill_peer_monotonic'] <= submit
        assert (submit < s['prefill_plan_monotonic']) == active
        assert s['prefill_bound_monotonic'] < g['prime_done_monotonic'] <= g['restore_handover_monotonic']
        if 'probe' in folder.name:
            checks = read(folder/('probe-%d.json' % item['rank']))
            assert len(checks) == 22 and all(c['equal'] for c in checks)
    print(folder.name, 'verified', flush=True)


def report(names):
    from experiments import native_load_report as audit
    audit.OUT = OUT
    result, common = {}, None
    for n in names:
        folder = OUT/n
        verify(folder)
        row, controls = audit.inspect(n)
        if OUT == PLANS:
            assert controls['env'].pop('EMBER_SAVED_PREFILL_PLANS') == ('1' if n[0] == 'F' else '0')
        else:
            assert controls['env'].pop('EMBER_EARLY_GRAPH_BUILD') == ARMS[n[0]]
        if common is None:
            common = controls
        assert common == controls, [k for k in common if common[k] != controls[k]]
        stats = row['summary']
        for key in ('prefill_peer','prefill_plan','prefill_bound'):
            stats[key] = max(x[key] for x in row['ranks'])
        for item, t in zip(read(folder/'engine.json')['rank_startup'], row['ranks'], strict=True):
            s, g = item['stages'], item['graph_materialize']
            t['plan_calls'] = s.get('prefill_plan_calls')
            t.update(early_window=g.get('build_before_bind_seconds',0),
                     cursor=g.get('early_build_cursor'), main=s['collective_prepare'],
                     reduce_norm=s['reduce_norm'], prefill=s['prefill_collective_prepare'])
        stats['build_overlap'] = min(t['early_window'] for t in row['ranks'])
        stats['peer_to_handover'] = stats['restore_handover']-stats['prefill_peer']
        stats['prepare_to_handover'] = stats['restore_handover']-stats['communication']
        result[n] = row
    RESULT = ROOT/'experiments/results'/OUT.name
    RESULT.mkdir(parents=True, exist_ok=True)
    common['files'] = {k:v for k,v in common['files'].items() if k.startswith(str(ROOT/'ember')+'/')
                       or k.endswith(('transfer.cpp','transfer.so','libcuda_hook.so',
                                      'libfoundry_ops.so','native_load.py','graph_handover.py'))}
    write(RESULT/'analysis.json',dict(controls=common, runs=result))
    for n, row in result.items():
        s = row['summary']
        print(n,' '.join('%s=%.5f'%(k,s[k]) for k in ('device','data_ready','communication',
              'prefill_peer','restore_submit','prefill_bound','prime_done','restore_handover',
              'ready','first','done','steady_tps','request_mib','peer_to_handover','build_overlap')))


if __name__ == '__main__':
    if sys.argv[2].startswith(('F', 'D2')):
        OUT = PLANS
    base.OUT = OUT
    base.MODES.update({k:'root' for k in ARMS})
    if sys.argv[1] == 'report':
        report(sys.argv[2:])
    else:
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        base.prepare = prepare
        base.run(*sys.argv[1:])
        verify(OUT/sys.argv[2])
