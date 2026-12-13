"""Server-side C64 SAVE validation and one LOAD per scheduling policy."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime


def main():
    root = Path(sys.argv[1]).resolve()
    runs = root.parent
    old = json.loads((runs/'current-stock-c64-mean-20261207/job.json').read_text())
    source = root/'source'
    env = {k: v for k, v in os.environ.items() if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
           and k not in ('PYTHONPATH', 'LD_PRELOAD')}
    env.update(old['env'])
    env.update(next(c['env'] for c in old['commands'] if c['name'] == 'round-01-ember'))
    runtime = runs/'restore-native-pipeline-20261204/runtime-v4'
    env['PYTHONPATH'] = f'{source}:{runtime}'
    env['CUDA_VISIBLE_DEVICES'] = '4,5,6,7'
    groups, records = [], []

    def write(name, value):
        (root/name).write_text(json.dumps(value, indent=2))

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    baseline = runs/'weight-layout-20261206/source-v2'
    differences = []
    production = {}
    for p in sorted((source/'ember').rglob('*.py')):
        rel = p.relative_to(source).as_posix()
        production[rel] = sha(p)
        q = baseline/rel
        if not q.exists() or q.read_bytes().replace(b'\r\n', b'\n') != p.read_bytes():
            differences.append(rel)
    expected = ['ember/cli.py', 'ember/cache/kv_vmm.py', 'ember/scheduling/scheduler.py', 'ember/distributed/config.py',
                'ember/distributed/engine.py', 'ember/distributed/worker.py', 'ember/distributed/worker_pipeline.py']
    assert differences == sorted(expected), differences
    binaries = [runtime/'foundry/libcuda_hook.so', runtime/'foundry/libfoundry_ops.so',
                Path(env['EMBER_BLAS_WORKSPACE_LIBRARY'])]
    # Runtime uses a platform-specific ops basename; record every shared object.
    binaries = sorted(set(p for p in binaries if p.exists()) | set(runtime.rglob('*.so')))
    recorded_env = set(old['env']) | {'PYTHONPATH', 'FOUNDRY_KERNEL_ATTR_COPY',
        'FOUNDRY_KERNEL_ATTR_VERIFY', 'FOUNDRY_EXEC_POOL_PREWARM_MEMORY', 'EMBER_BLAS_WORKSPACE_LIBRARY'}
    identity = {'source': production, 'changed_vs_qualified': differences,
                'env': {k: env[k] for k in sorted(recorded_env)},
                'binaries': {str(p): sha(p) for p in binaries},
                'local_base_commit': '70450d2',
                'server_checkout': subprocess.check_output(['git', '-C', str(runs.parent.parent),
                                                           'rev-parse', 'HEAD'], text=True).strip()}
    write('identity.json', identity)
    tests = ['test_worker_pipeline', 'test_tp_engine', 'test_tp_contract', 'test_scheduler',
             'test_prefix_cache', 'test_memory_budget', 'test_kv_residency', 'test_chunk_prefill',
             'test_batched_prefill', 'test_step_resources', 'test_prefill_borrow']
    cpu_env = dict(env, CUDA_VISIBLE_DEVICES='')
    with (root/'cpu-tests.log').open('w') as log:
        check = subprocess.run([sys.executable, '-m', 'unittest', *('tests.'+t for t in tests)],
                               cwd=source, env=cpu_env, stdout=log, stderr=subprocess.STDOUT)
    assert check.returncode == 0, 'CPU checks failed; see cpu-tests.log'
    print('CPU checks passed', flush=True)
    if '--cpu-only' in sys.argv:
        return

    def allocation():
        state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', '4','5','6','7']))
        now = datetime.fromisoformat(state['now'])
        lease = next(a for a in state['my_allocations'] if a['kind'] == 'reservation'
                     and a['state'] == 'active' and set(a['active_gpu_ids']) >= {'4','5','6','7'}
                     and datetime.fromisoformat(a['start']) <= now < datetime.fromisoformat(a['end']))
        assert state['monitor']['fresh'] and not state['monitor']['error']
        processes = subprocess.check_output(['nvidia-smi', '-i', '4,5,6,7',
            '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
        assert not processes, processes
        return state, lease

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        state, lease = allocation()
        write('scheduler-before.json', state)
        write('allocation.json', lease)
        harness = source/'experiments/compare_c64_stock_load.py'
        fixture = runs/'graph-memory-20261206/candidate/candidate/ember-load/summary.json'
        for name, mode, overlap in [('save', 'save', True), ('baseline', 'load', False),
                                    ('overlap', 'load', True)]:
            allocation()
            args = [sys.executable, str(harness), '--engine', 'ember', '--mode', mode,
                    '--out', str(root/name), '--archive', str(root/'archive'), '--fixture', str(fixture)]
            if overlap:
                args.append('--overlap-schedule')
            with (root/(name+'.log')).open('w') as log:
                started = time.monotonic()
                process = subprocess.Popen(args, cwd=source, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                groups.append(process.pid)
                process.wait(timeout=400)
            row = {'name': name, 'args': args, 'exit_code': process.returncode,
                   'start_monotonic': started, 'wall_seconds': time.monotonic()-started}
            ready = root/name/'ready.json'
            if ready.exists():
                row['startup_seconds'] = json.loads(ready.read_text())['ready_monotonic'] - started
            records.append(row)
            write('commands.json', records)
            print(json.dumps(row), flush=True)
            assert process.returncode == 0, f'{name} failed'
        baseline_result = json.loads((root/'baseline/summary.json').read_text())
        candidate = json.loads((root/'overlap/summary.json').read_text())
        assert baseline_result['tokens'] == candidate['tokens']
        assert baseline_result['input_ids'] == candidate['input_ids']
        assert baseline_result['execution'] == candidate['execution']
        for a, b in zip(baseline_result['rank_final'], candidate['rank_final']):
            for key in ('graph_replay_buckets', 'prefill_batch_calls', 'prefill_tokens', 'chunk_prefill_calls'):
                assert a[key] == b[key], (key, a[key], b[key])
            assert b['prefill_async_submissions'] == b['prefill_completion_fences'] > 0
            assert a['prefill_async_submissions'] == 0
        summary = {name: {k: r[k] for k in ('tokens_per_second', 'generation_seconds', 'api_startup_seconds',
                                          'after_memory_mib', 'execution')}
                   for name, r in [('baseline', baseline_result), ('overlap', candidate)]}
        summary['throughput_change_pct'] = 100*(candidate['tokens_per_second']/baseline_result['tokens_per_second']-1)
        summary['startup_seconds'] = {r['name']: r['startup_seconds'] for r in records}
        summary['passed'] = True
        write('comparison.json', summary)
        assert identity['binaries'] == {str(p): sha(p) for p in binaries}
        print(json.dumps(summary), flush=True)
    finally:
        # Only process groups created by this driver; the user's reservation stays.
        for group in groups:
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
        state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', '4','5','6','7']))
        write('scheduler-final.json', state)
        write('cleanup.json', {'process_groups': groups, 'claims_created': [], 'reserves_cancelled': [],
            'gpu_processes': subprocess.check_output(['nvidia-smi', '-i', '4,5,6,7',
                '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()})


if __name__ == '__main__':
    main()
