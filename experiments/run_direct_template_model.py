"""Direct shared-section model qualification and paired measurements on h20."""
import argparse
import json
import os
import re
from pathlib import Path
import runpy
import signal
import subprocess
import sys

from experiments.analyze_sglang_controlled_suite import read_arm
from experiments.prepare_sglang_batch_diagnostic import patch, INSERT


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def direct_view_count(log):
    rows = re.findall(r'\[Ember direct template\] rank=(\d+) nodes=(\d+) shared=(\d+) binding=(\d+) materialized=(\d+)', log)
    # Foundry's execution-pool prewarm and actual Phase 1 each read 64 graphs.
    if len(rows) != 512 or any(r[-1] != '0' for r in rows) or any(sum(r[0]==str(rank) for r in rows)!=128 for rank in range(4)):
        raise ValueError('expected 64 direct views per rank in prewarm and actual build')
    return len(rows)


def qualify_controls(root):
    reference = None
    arms = []
    for index, mode in enumerate(('baseline', 'direct')):
        key = f'controlled-{index}-{mode}'
        output = root/key
        result=json.loads((output/'summary.json').read_text())
        if not result['all_passed']:
            raise ValueError('incomplete controlled requests')
        compared, stats=read_arm(output/'arm0-load')
        reference=compared if reference is None else reference
        if compared!=reference:
            raise ValueError('direct output/EOS/actual shape differs from baseline')
        native=json.loads((root.parent/'tp4-template-model-2026-11-29a/native-controlled-reference.json').read_text())
        expected={f"{c['key']}/r0/i{i}":(r['token_ids'],r['finish_reason']) for c in native['cases'] if c['run']==0 for i,r in enumerate(c['requests'])}
        if expected!={k:(v['tokens'],v['finish_reason']) for k,v in compared.items()}:
            raise ValueError('native output comparison failed')
        count=direct_view_count((output/'arm0-load/server.log').read_text(encoding='utf-8')) if mode=='direct' else 0
        arms.append(dict(key=key,phase='controlled',mode=mode,model=result['arms'][0],direct_views=count,
            correctness=dict(**stats,native_outputs_equal=True,baseline_shapes_equal=True)))
    write(root/'correctness-qualification.json',dict(all_passed=True,arms=arms))
    return arms


def run(root, claim, gpus, worker, measurements_only=False):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_sglang_custom_ar_screen import allocation, wait_gpus_empty
    instrumented = INSERT in worker.read_text()
    if instrumented == measurements_only or not json.loads((root/'cpp-view-check.json').read_text())['all_passed']:
        raise ValueError('CPU reader verification and diagnostic preparation must precede claim')
    allocation(claim, gpus, 'claim')
    summary = dict(claim_id=claim, gpu_ids=gpus, capture_backed=True,
        full_rank_graph_files=0, all_passed=False, arms=[])
    if measurements_only:
        summary['arms']=qualify_controls(root)
        summary['diagnostic_removed_before_timing']=True
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, interrupted)
    reference = None
    os.environ['EMBER_FOUNDRY_BINARY_AUDIT'] = '1'
    try:
        phases=[('controlled', ['baseline', 'direct']),
            ('startup', ['baseline', 'direct', 'direct', 'baseline']),
            ('performance', ['baseline', 'direct', 'direct', 'baseline'])]
        for phase, modes in phases[1:] if measurements_only else phases:
            for index, mode in enumerate(modes):
                key = f'{phase}-{index}-{mode}'
                output = root / key
                overlay = '/home/kanascale/ember-baselines/overlays/sglang-direct-' + ('baseline' if mode == 'baseline' else 'template')
                os.environ['PYTHONPATH'] = overlay + ':/home/kanascale/Ember'
                argv = [str(Path(__file__).with_name('run_sglang_foundry_tp2.py')),
                    '--claim-id', claim, '--gpus', *gpus, '--model', '/home/kanascale/models/Qwen3-32B',
                    '--output', str(output), '--sglang-commit', 'b8eab207d843333be3a5a6739678dd59fe47e89a',
                    '--modes', 'load', '--existing-config', str(root/f'{mode}.toml'),
                    '--tp4-pull-restore', '--concurrency', '1', '32', '64',
                    '--source-manifest', str(root/f'{mode}-source.json'), '--single-load-budget', '300']
                if phase == 'controlled':
                    argv += ['--controlled-suite', 'tp4-boundary', '--runs', '1']
                elif phase == 'startup':
                    argv += ['--smoke', '--startup-probe', '--runs', '1']
                else:
                    argv += ['--runs', '3']
                print(f'BEGIN {key}', flush=True)
                sys.argv = argv
                runpy.run_path(argv[0], run_name='__main__')
                result = json.loads((output/'summary.json').read_text())
                if not result['all_passed']:
                    raise ValueError(f'model requests incomplete: {key}')
                log = (output/'arm0-load/server.log').read_text(encoding='utf-8')
                direct_lines = [line for line in log.splitlines() if '[Ember direct template]' in line]
                if mode == 'direct':
                    direct_view_count(log)
                record = dict(key=key, phase=phase, mode=mode, model=result['arms'][0],
                              direct_views=len(direct_lines))
                if phase == 'controlled':
                    compared, stats = read_arm(output/'arm0-load')
                    reference = compared if reference is None else reference
                    if compared != reference:
                        raise ValueError('direct output/EOS/actual shape differs from baseline')
                    native = json.loads((root.parent/'tp4-template-model-2026-11-29a/native-controlled-reference.json').read_text())
                    expected = {f"{c['key']}/r0/i{i}": (r['token_ids'], r['finish_reason'])
                        for c in native['cases'] if c['run']==0 for i,r in enumerate(c['requests'])}
                    if expected != {k:(v['tokens'],v['finish_reason']) for k,v in compared.items()}:
                        raise ValueError('rebuilt runtime differs from native output/EOS reference')
                    record['correctness'] = dict(**stats, native_outputs_equal=True, baseline_shapes_equal=True)
                summary['arms'].append(record)
                write(root/'model-summary.json', summary)
                print(f'PASS {key}', flush=True)
            if phase == 'controlled':
                patch(worker, restore=True)
                summary['diagnostic_removed_before_timing'] = True
        summary['all_passed'] = True
    finally:
        write(root/'model-summary.json', summary)
        wait_gpus_empty(gpus)
        release = json.loads(subprocess.check_output(['scheduler','claim','release',claim], text=True))
        write(root/('measurement-claim-release.json' if measurements_only else 'claim-release.json'), release)
        if worker.with_suffix('.py.ember-batch-original').exists():
            patch(worker, restore=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--claim-id')
    p.add_argument('--gpus', nargs='+')
    p.add_argument('--worker', type=Path)
    p.add_argument('--qualify-controls',action='store_true')
    p.add_argument('--measurements-only',action='store_true')
    args=p.parse_args()
    if args.qualify_controls:
        qualify_controls(args.root.resolve())
        print('Complete controlled outputs, EOS, shapes, native reference and 512 direct views passed.')
    else:
        if not args.claim_id or not args.gpus or not args.worker:
            p.error('GPU execution requires claim, GPUs and worker')
        run(args.root.resolve(),args.claim_id,args.gpus,args.worker,args.measurements_only)
