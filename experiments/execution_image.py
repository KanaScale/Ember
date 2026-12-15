"""SAVE once, then compare module construction with direct image binding on h20."""
from pathlib import Path
import signal
import sys

from experiments import native_load as base
from experiments import startup_fairness as bench
from experiments.startup_fairness import ROOT, RUNS, read, write

OUT = RUNS/'execution-image-20261215'
ARCHIVE = OUT/'archive'
PREPARE = base.prepare


def prepare(folder, arm, lease):
    cmd, env, archive, files, ref, spec = PREPARE(folder, 'E', lease)
    receipt = read(folder/'command.json')
    flags = receipt['env']
    flags.update(EMBER_EXECUTION_IMAGE='0' if folder.name.startswith('M') else '1',
                 EMBER_SAVED_PREFILL_PLANS='1')
    if arm == 'save-base':
        cfg = read(RUNS/'weight-transfer-20261215/save/config.json')
        cfg['archive'] = str(archive)
        write(folder/'config.json', cfg)
        flags.update(EMBER_WEIGHT_INDEX='1', EMBER_EXPERIMENT_GPUS='4,5,6,7')
        cmd = [cmd[0], '-B', '-m', 'experiments.runtime_startup_pipeline_gpu', '--child',
               str(folder/'config.json'), str(folder)]
        receipt['argv'] = cmd
    if 'probe' in folder.name:
        flags['EMBER_PREFILL_KV_CHECK'] = str(folder)
    env.update(flags)
    write(folder/'command.json', receipt)
    files.extend([Path(__file__).resolve(), ROOT/'experiments/startup_prime.py',
                  ROOT/'experiments/runtime_startup_pipeline_gpu.py'])
    return cmd, env, archive, files, ref, spec


def verify(folder):
    image = folder.name[0] == 'I'
    for rank in read(folder/'engine.json')['rank_startup']:
        s = rank['stages']
        assert ('early_model_meta' in s) != image and ('adapter_ready' in s) != image
        assert s['prefill_plan_source'] == 'archive' and s['prefill_plan_calls'] == 22
        if image:
            info = s['execution_image']
            assert info['blocks'] == 64 and info['weights'] == 515 and info['parameters'] == 0
            assert 'model_build_breakdown' not in s and not s['prefill_warmup_forward_calls']
        if 'probe' in folder.name:
            checks = read(folder/('probe-%d.json' % rank['rank']))
            assert len(checks) == 22 and all(c['equal'] for c in checks)
    print(folder.name, 'verified', flush=True)


def report(names):
    from experiments import native_load_report as audit
    audit.OUT = OUT
    common, runs = None, {}
    probe_name = names.pop(0) if 'probe' in names[0] else 'I_probe'
    for name in names:
        folder = OUT/name
        verify(folder)
        row, controls = audit.inspect(name)
        assert controls['env'].pop('EMBER_EXECUTION_IMAGE') == ('1' if name[0] == 'I' else '0')
        if probe_name != 'I_probe':
            row['early_meta'] = controls['startup'].pop('early_meta')
            assert row['early_meta'] == (name[0] == 'M')
        if common is None:
            common = controls
        assert common == controls, [k for k in common if common[k] != controls[k]]
        s = row['summary']
        ranks = read(folder/'engine.json')['rank_startup']
        s['views_ms'] = max((t['weight_views_end']-t['weight_views_begin'])*1000 for t in row['ranks'])
        for key in ('early_model_meta','image_read','model_created','model_storage_and_kv_ready'):
            s[key] = max(x['stages'].get(key,0) for x in ranks)
        row['image'] = [x['stages'].get('execution_image') for x in ranks]
        for r, t in zip(ranks, row['ranks'], strict=True):
            st = r['stages']
            t['allocate'] = st['collective_prepare']['allocate']
            t['kv_ready'] = t['device'] + st['model_storage_and_kv_ready'] - st['device_ready']
        s['kv_ready'] = max(t['kv_ready'] for t in row['ranks'])
        s['allocate'] = max(t['allocate'] for t in row['ranks'])
        runs[name] = row
        print(name, ' '.join('%s=%.5f'%(k,s[k]) for k in ('device','data_ready','communication','restore_submit',
              'restore_handover','ready','first','done','steady_tps','request_mib','views_ms')))
    result = ROOT/'experiments/results'/OUT.name
    result.mkdir(parents=True, exist_ok=True)
    common['files'] = {k:v for k,v in common['files'].items() if k.startswith(str(ROOT/'ember')+'/')
                       or k.endswith(('transfer.cpp','transfer.so','libcuda_hook.so','libfoundry_ops.so',
                                      'native_load.py','execution_image.py'))}
    verify(OUT/probe_name)
    checks = read(OUT/probe_name/'probe.json')
    assert checks['graphs'] == read(OUT/'S/summary.json')['graph_checks']
    for n in ('S', probe_name):
        before, after = (read(OUT/n/(key+'.json')) for key in ('before','after'))
        if n == 'S':
            before['archive'] = after['archive']
        assert before == after and not read(OUT/n/'cleanup.json')['remaining']
        assert after['archive'] == read(OUT/names[0]/'before.json')['archive']
    probe = dict(decode=sum(len(row['graphs']) for row in checks['graphs']),
                 replies=len(checks['replies']), prefill_kv=sum(len(read(path))
                 for path in (OUT/probe_name).glob('probe-*.json')))
    target = 'analysis.json' if probe_name == 'I_probe' else 'preloaded.json'
    write(result/target, dict(controls=common, runs=runs, save=read(OUT/'S/cost.json'), probe=probe))


if __name__ == '__main__':
    base.ARCHIVE = ARCHIVE
    base.OUT = OUT
    base.MODES.update(M='root', I='root', S='root')
    if sys.argv[1] == 'report':
        report(sys.argv[2:])
    else:
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        base.prepare = bench.prepare = prepare
        lease, name = sys.argv[1:]
        if name == 'S':
            bench.OUT = OUT
            bench.run(name, 'save-base', lease)
        else:
            base.run(lease, name)
            verify(OUT/name)
