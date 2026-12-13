"""Bounded TP4 model qualification of a capture-backed archive bridge.

Runs the existing qualified runner in-process so its finally blocks own server
cleanup. This controller owns the supplied claim and releases it on completion.
All durations are recorded on the server; prepared archive and deployment
materialization costs are reported separately. No capture reduction is implied.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time

from ember.research.foundry_template_archive import materialize
from experiments.analyze_sglang_controlled_suite import read_arm


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def verify(root, source):
    """Check every emitted file, not just the graphs exercised by inference."""
    trees = [root / 'baseline-check', root / 'template-check']
    files = [{p.relative_to(t) for p in t.rglob('*') if p.is_file()} for t in [source, *trees]]
    if not files[0] == files[1] == files[2]:
        raise ValueError('archive file sets differ')
    binaries = json_records = 0
    hashes = {}
    for name in sorted(files[0]):
        original, baseline, template = [(t / name).read_bytes() for t in [source, *trees]]
        if baseline != template:
            raise ValueError(f'baseline/template file mismatch: {name}')
        if name.name.startswith('graph_') and name.suffix == '.json':
            if json.loads(original) != json.loads(template):
                raise ValueError(f'original JSON mismatch: {name}')
            json_records += 1
        elif original != template:
            raise ValueError(f'original binary/metadata mismatch: {name}')
        binaries += name.suffix == '.cugraph'
        hashes[name.as_posix()] = hashlib.sha256(template).hexdigest()
    result = dict(all_passed=True, files=len(files[0]), binary_graphs=binaries,
                  json_graphs=json_records, materialized_sha256=hashes)
    write(root / 'round-trip-verification.json', result)
    return result


def run(root, claim, gpus, worker):
    # Direct-script imports used by the established runner.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_sglang_custom_ar_screen import allocation, wait_gpus_empty
    from experiments.prepare_sglang_batch_diagnostic import patch, INSERT
    if INSERT not in worker.read_text():
        raise ValueError('install and verify the shape diagnostic before claiming GPUs')
    allocation(claim, gpus, 'claim')
    summary = dict(claim_id=claim, gpu_ids=gpus, capture_backed=True,
                   semantic_bindings=False, all_passed=False, arms=[])
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, interrupted)
    try:
        reference = None
        phases = [('controlled', ['baseline', 'template']),
                  ('startup', ['baseline', 'template', 'template', 'baseline']),
                  ('performance', ['baseline', 'template', 'template', 'baseline'])]
        for phase, modes in phases:
            for index, mode in enumerate(modes):
                key = f'{phase}-{index}-{mode}'
                archive = root / f'{mode}-check'
                stage_seconds = 0
                if phase == 'startup':
                    archive = root / f'{key}-archive'
                    start = time.perf_counter()
                    stage = materialize(root / mode, archive)
                    stage_seconds = time.perf_counter() - start
                    write(root / f'{key}-materialize.json', {**stage, 'wall_seconds': stage_seconds})
                config = root / f'{key}.toml'
                config.write_text('base_addr = 0x600000000000\nregion_size = "256GB"\n'
                                  f'workspace_root = "{archive}"\n')
                output = root / key
                argv = [str(Path(__file__).with_name('run_sglang_foundry_tp2.py')),
                        '--claim-id', claim, '--gpus', *gpus,
                        '--model', '/home/kanascale/models/Qwen3-32B',
                        '--output', str(output), '--sglang-commit',
                        'b8eab207d843333be3a5a6739678dd59fe47e89a',
                        '--modes', 'load', '--existing-config', str(config),
                        '--tp4-pull-restore', '--concurrency', '1', '32', '64']
                if phase == 'controlled':
                    argv += ['--controlled-suite', 'tp4-boundary', '--runs', '1']
                elif phase == 'startup':
                    argv += ['--smoke', '--startup-probe', '--runs', '1']
                else:
                    argv += ['--runs', '3']
                print(f'BEGIN {key}', flush=True)
                sys.argv = argv
                runpy.run_path(argv[0], run_name='__main__')
                result = json.loads((output / 'summary.json').read_text())
                if not result['all_passed']:
                    raise ValueError(f'model runner failed: {key}')
                arm = result['arms'][0]
                record = dict(key=key, phase=phase, mode=mode, output=str(output),
                              materialize_seconds=stage_seconds, model=arm)
                if phase == 'controlled':
                    compared, stats = read_arm(output / 'arm0-load')
                    if reference is None:
                        reference = compared
                    if compared != reference:
                        raise ValueError('template tokens/EOS/execution shapes differ from baseline')
                    native = json.loads((root / 'native-controlled-reference.json').read_text())
                    expected = {f"{c['key']}/r0/i{i}": (r['token_ids'], r['finish_reason'])
                                for c in native['cases'] if c['run'] == 0
                                for i, r in enumerate(c['requests'])}
                    if expected != {k: (v['tokens'], v['finish_reason']) for k, v in compared.items()}:
                        raise ValueError('outputs/EOS differ from qualified native reference')
                    record['correctness'] = dict(**stats, native_outputs_equal=True,
                                                  baseline_shapes_equal=True)
                if phase == 'startup':
                    record['stage_plus_process_to_first_completion_seconds'] = (
                        stage_seconds + arm['process_to_first_completion_seconds'])
                summary['arms'].append(record)
                write(root / 'model-summary.json', summary)
                print(f'PASS {key}', flush=True)
            if phase == 'controlled':
                patch(worker, restore=True)
                summary['diagnostic_removed_before_timing'] = True
        summary['all_passed'] = True
    finally:
        write(root / 'model-summary.json', summary)
        # Release only after fresh observations show all owned workers stopped.
        wait_gpus_empty(gpus)
        release = json.loads(subprocess.check_output(['scheduler', 'claim', 'release', claim], text=True))
        write(root / 'claim-release.json', release)
        if worker.with_suffix('.py.ember-batch-original').exists():
            patch(worker, restore=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--verify-source', type=Path)
    p.add_argument('--claim-id')
    p.add_argument('--gpus', nargs='+', default=['4', '5', '6', '7'])
    p.add_argument('--worker', type=Path)
    args = p.parse_args()
    if args.verify_source:
        result = verify(args.root.resolve(), args.verify_source.resolve())
        print(json.dumps({k: v for k, v in result.items() if k != 'materialized_sha256'}))
    elif args.claim_id:
        if not args.worker:
            p.error('--worker is required for diagnostic cleanup')
        if not json.loads((args.root / 'round-trip-verification.json').read_text())['all_passed']:
            p.error('CPU round-trip gate must pass before GPU execution')
        run(args.root.resolve(), args.claim_id, args.gpus, args.worker)
    else:
        p.error('choose CPU verification or a supplied GPU claim')


if __name__ == '__main__':
    main()
