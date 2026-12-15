"""Same image SAVE, cumulative LOAD comparison on the TP4 service workload."""
from pathlib import Path
import os
import signal
import sys

from experiments import execution_image as image
from experiments import native_load as base
from experiments import startup_fairness as bench
from experiments.startup_fairness import ROOT, RUNS, read, write

OUT = RUNS / 'image-startup-20261215-bind'
ARCHIVE = OUT / os.environ.get('EMBER_TRIAL_ARCHIVE', 'archive')
MODES = dict(base='off', comm='comm', ops='operators', full='full')


def prepare(folder, arm, lease):
    cmd, env, archive, files, ref, spec = image.prepare(folder, arm, lease)
    receipt = read(folder/'command.json')
    phase = 'full' if arm == 'save-base' else MODES[folder.name.split('_')[1]]
    receipt['env']['EMBER_IMAGE_STARTUP'] = env['EMBER_IMAGE_STARTUP'] = phase
    write(folder/'command.json', receipt)
    files.append(Path(__file__).resolve())
    return cmd, env, archive, files, ref, spec


def verify(folder):
    image.verify(folder)
    phase = MODES[folder.name.split('_')[1]]
    for item in read(folder/'engine.json')['rank_startup']:
        s = item['stages']
        comm, ops = phase in ('comm','full'), phase in ('operators','full')
        assert s.get('image_startup', {}) == (dict(communication=comm, operators=ops) if comm or ops else {})
        assert ('triton_key' not in s) == ops
        assert s.get('image_kernels', 0) == (4 if ops else 0)
        for k in ('collective_prepare','prefill_collective_prepare'):
            assert (s[k]['warmup'] == 0) == comm
        assert not s['startup_plan']['early_meta']


def report(names):
    from experiments import native_load_report as audit
    audit.OUT = OUT
    common, runs = None, {}
    for name in names:
        folder = OUT/name
        verify(folder)
        row, ctrl = audit.inspect(name)
        phase = ctrl['env'].pop('EMBER_IMAGE_STARTUP')
        assert phase == MODES[name.split('_')[1]]
        if common is None:
            common = ctrl
        assert common == ctrl, [k for k in common if common[k] != ctrl[k]]
        s = row['summary']
        for r,t in zip(read(folder/'engine.json')['rank_startup'], row['ranks'], strict=True):
            st = r['stages']
            t.update(main=st['collective_prepare'], private=st['prefill_collective_prepare'],
                     kernels=st.get('image_kernels',0), bind_kernels=st.get('image_kernel_bind',0),
                     key=st.get('triton_key',0), key_wait=st.get('triton_key_wait',0),
                     kv=t['device'] + st['model_storage_and_kv_ready'] - st['device_ready'])
        for k in ('kv','prefill_peer','prefill_bound','bind_kernels','key','key_wait','cuda_init'):
            s[k] = max(r[k] for r in row['ranks'])
        s['phase'] = phase
        runs[name] = row
        print(name, ' '.join('%s=%.5f'%(k,s[k]) for k in ('device','communication','prefill_peer',
              'data_ready','restore_submit','prime','restore_handover','ready','first','done','steady_tps','request_mib')))
    common['files'] = {k:v for k,v in common['files'].items() if k.startswith(str(ROOT/'ember')+'/')
                       or k.endswith(('transfer.cpp','transfer.so','libcuda_hook.so','libfoundry_ops.so',
                                      'native_load.py','execution_image.py','image_startup.py'))}
    probe = OUT/'I_full_probe'
    verify(probe)
    checks = read(probe/'probe.json')
    assert checks['graphs'] == read(OUT/'S/summary.json')['graph_checks']
    for folder in (OUT/'S', probe):
        before, after = (read(folder/(key+'.json')) for key in ('before','after'))
        if folder.name == 'S':
            before['archive'] = after['archive']
        assert before == after and not read(folder/'cleanup.json')['remaining']
        assert after['archive'] == read(OUT/names[0]/'before.json')['archive']
    result = ROOT/'experiments/results'/OUT.name
    result.mkdir(parents=True, exist_ok=True)
    write(result/'analysis.json', dict(controls=common, runs=runs, save=read(OUT/'S/cost.json'),
          probe=dict(decode=sum(len(x['graphs']) for x in checks['graphs']), replies=len(checks['replies']),
                     prefill_kv=sum(len(read(p)) for p in probe.glob('probe-*.json')))))


if __name__ == '__main__':
    base.ARCHIVE = ARCHIVE
    base.OUT = OUT
    base.MODES.update(I='root', S='root')
    if sys.argv[1] == 'report':
        report(sys.argv[2:])
    else:
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        base.prepare = bench.prepare = prepare
        lease, name = sys.argv[1:]
        if name[0] == 'S':
            bench.OUT = OUT
            bench.run(name, 'save-base', lease)
        else:
            base.run(lease, name)
            verify(OUT/name)
