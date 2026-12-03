"""One opt-in TP4 representative SAVE to obtain selected graph call ownership.

The allocation is released even if startup, capture or analysis fails.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys


def run(root: Path, lease_id: str, lease_kind: str,
        gpus: tuple[str, ...], budget: int,
        indices: tuple[int, ...] = (63,)):
    repo = Path(os.environ.get('EMBER_REPO_ROOT',
                               Path(__file__).resolve().parent.parent)).resolve()
    if len(gpus) != 4 or len(set(gpus)) != 4:
        raise ValueError('exactly four distinct allocated GPU IDs required')
    if root.exists():
        raise FileExistsError(root)
    if lease_kind not in ('claim', 'reservation'):
        raise ValueError('invalid GPU lease kind')
    if (not indices or len(set(indices)) != len(indices)
            or any(type(index) is not int or index not in range(64)
                   for index in indices)):
        raise ValueError('invalid selected graph indices')
    sys.path.insert(0, str(repo))
    from experiments.run_sglang_custom_ar_screen import allocation, wait_gpus_empty
    from experiments.prepare_sglang_batch_diagnostic import patch
    from experiments.analyze_sglang_controlled_suite import read_arm

    worker = Path('/home/kanascale/ember-baselines/sglang-foundry-dep-b8eab/python/sglang/srt/managers/tp_worker.py')
    result = {'capture_and_output_passed': False,
              'semantic_mapping_validated': False,
              'lease_id': lease_id, 'lease_kind': lease_kind, 'gpus': gpus,
              'representative_full_capture_used': True}
    original_handlers = {}

    def interrupted(number, frame):
        raise KeyboardInterrupt(f'signal {number}')

    try:
        allocation(lease_id, list(gpus), lease_kind)
        root.mkdir(exist_ok=False, parents=True)
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            original_handlers[number] = signal.getsignal(number)
            signal.signal(number, interrupted)
        patch(worker)
        selected = indices != (63,)
        selected_dir = repo / 'experiments/runs/graph63-current-native-20261201'
        overlay = (selected_dir / 'all-graph-trace-overlay' if selected
                          else 'experiments/overlays/graph63-missing-trace')
        if not selected:
            overlay = repo / overlay
        trace_source = (selected_dir / 'trace_selected_calls_20261201.py' if selected
                               else 'experiments/trace_graph63_missing_calls.py')
        if not selected:
            trace_source = repo / trace_source
        os.environ['PYTHONPATH'] = ':'.join((str(overlay),
            '/home/kanascale/ember-baselines/overlays/sglang-direct-template',
            str(repo), str(selected_dir)))
        os.environ['EMBER_TRACE_GEMM_CALLS'] = '1'
        os.environ['EMBER_GEMM_TRACE_INDICES'] = ','.join(map(str, indices))
        if selected:
            os.environ['EMBER_TRACE_SGLANG_CALLS'] = '1'
            os.environ['EMBER_TRACE_COPY_CALLS'] = '1'
        os.environ['EMBER_TRACE_GRAPH63_MISSING'] = '1'
        os.environ['EMBER_TRACE_MISSING_INDICES'] = ','.join(map(str, indices))
        result['trace_indices'] = indices
        result['sources'] = {str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (trace_source,
                         repo / 'experiments/trace_model_gemm_calls.py',
                         repo / 'experiments/foundry_tp4_pull_probe.py',
                         overlay / 'sitecustomize.py',
                         repo / 'experiments/run_sglang_foundry_tp2.py', Path(__file__))}
        argv = [str(repo / 'experiments/run_sglang_foundry_tp2.py'),
            '--reservation-id' if lease_kind == 'reservation' else '--claim-id',
            lease_id, '--gpus', *gpus,
            '--model', '/home/kanascale/models/Qwen3-32B',
            '--output', str(root / 'save'),
            '--sglang-commit', 'b8eab207d843333be3a5a6739678dd59fe47e89a',
            '--modes', 'save', '--source-manifest',
            str(repo / 'experiments/runs/tp4-direct-template-2026-11-29a/direct-source.json'),
            '--tp4-pull-observe', '--single-save-budget', str(budget),
            '--concurrency', '1', '32', '64', '--controlled-suite', 'tp4-boundary', '--runs', '1']
        sys.argv = argv
        sys.path.insert(0, str(repo / 'experiments'))
        runpy.run_path(argv[0], run_name='__main__')
        actual, stats = read_arm(root / 'save/arm0-save')
        expected, _ = read_arm(repo / 'experiments/runs/tp4-direct-template-2026-11-29a/controlled-1-direct/arm0-load')
        if actual != expected:
            raise ValueError('instrumented SAVE output differs from qualified reference')
        traces = [root / 'save/archive/rank_0' / f'ember-missing-calls-{index}.json'
                  for index in indices]
        if not all(path.is_file() for path in traces):
            raise ValueError('selected rank-0 call trace absent')
        result.update(capture_and_output_passed=True, correctness=stats,
                      traces=[str(path.relative_to(root)) for path in traces])
    finally:
        if root.exists():
            (root / 'trace-summary.json').write_text(json.dumps(result, indent=2) + '\n')
        try:
            if worker.with_suffix('.py.ember-batch-original').exists():
                patch(worker, restore=True)
        finally:
            try:
                wait_gpus_empty(list(gpus))
            finally:
                release = json.loads(subprocess.check_output(
                    ['scheduler', 'reserve', 'cancel', lease_id] if lease_kind == 'reservation'
                    else ['scheduler', 'claim', 'release', lease_id], text=True))
                if root.exists():
                    (root / 'lease-release.json').write_text(json.dumps(release, indent=2) + '\n')
                for number, handler in original_handlers.items():
                    signal.signal(number, handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    leases = parser.add_mutually_exclusive_group(required=True)
    leases.add_argument('--claim-id')
    leases.add_argument('--reservation-id')
    parser.add_argument('--gpus', nargs=4, required=True)
    parser.add_argument('--budget', type=int, default=480)
    parser.add_argument('--indices', nargs='+', type=int, default=[63])
    args = parser.parse_args()
    run(args.root.resolve(), args.reservation_id or args.claim_id,
        'reservation' if args.reservation_id else 'claim',
        tuple(args.gpus), args.budget, tuple(args.indices))
