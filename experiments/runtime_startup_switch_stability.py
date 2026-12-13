"""Six balanced rounds of the meta-prewarm and exact-CuTe LOAD switches."""
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

import runtime_four_startup_metrics as bench


ROOT = bench.ROOT
LEASE = 'r_290e9b0996604babaf0c69b75679336e'
CONFIGS = {
    '00': bench.EMBER_CONFIG,
    '10': bench.EMBER_CONFIG,
    '01': ROOT / 'experiments/runs/runtime-exact-cute-save-http-20261210/exact-load-config.json',
    '11': ROOT / 'experiments/runs/runtime-exact-cute-save-http-20261210/exact-load-config.json',
}
ORDERS = (
    ('00', '10', '11', '01'),
    ('10', '01', '00', '11'),
    ('01', '11', '10', '00'),
    ('11', '00', '01', '10'),
    ('00', '11', '01', '10'),
    ('11', '10', '00', '01'),
)
COMMON = dict(EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_CPU_THREADS='8',
              EMBER_WEIGHT_TRANSFER_OVERLAP='1', EMBER_EARLY_CUDA_INIT='1',
              EMBER_MODEL_STAGE_PROFILE='1')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity():
    files = [ROOT / name for name in (
        'ember/models/exact_cute_norm.py', 'ember/models/prepared_norm.py',
        'ember/models/dense_tp.py', 'ember/distributed/worker.py', 'ember/weights/weight_pipeline.py',
        'ember/graphs/graph_manager.py', 'ember/models/adapter.py',
        'experiments/runtime_four_startup_metrics.py',
        'experiments/runtime_startup_switch_stability.py',
        'experiments/runs/restore-native-pipeline-20261204/runtime-v4/foundry/libfoundry_ops.so',
        'experiments/runs/restore-native-pipeline-20261204/runtime-v4/foundry/libcuda_hook.so',
        'experiments/runs/runtime-exact-cute-save-http-20261210/exact-archive/complete.json',
        'experiments/runs/runtime-tokenizer-overlap-20261210/candidate-load/config.json',
        'experiments/runs/runtime-exact-cute-save-http-20261210/exact-load-config.json',
    )]
    baseline = json.loads(bench.EMBER_CONFIG.read_text())
    files.append(Path(baseline['archive']) / 'complete.json')
    return {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'status': subprocess.check_output(['git', 'status', '--short'], text=True),
            'diff_sha256': hashlib.sha256(subprocess.check_output(['git', 'diff', '--binary'])).hexdigest(),
            'hashes': {str(p): sha(p) for p in files}, 'lease': LEASE, 'gpus': bench.GPUS}


def values(row):
    return {'ready': row['startup_seconds'], 'first': row['first']['seconds'],
            'tps': row['four']['tokens_per_second']}


def analysis(rounds):
    by_arm = {arm: [values(row['results'][arm]) for row in rounds] for arm in CONFIGS}
    arm_stats = {arm: {name: {'median': statistics.median(v[name] for v in values_),
                              'min': min(v[name] for v in values_),
                              'max': max(v[name] for v in values_)}
                       for name in ('ready', 'first', 'tps')}
                 for arm, values_ in by_arm.items()}
    comparisons = {}
    for label, base, candidate in (
        ('meta_without_exact', '00', '10'), ('meta_with_exact', '01', '11'),
        ('exact_without_meta', '00', '01'), ('exact_with_meta', '10', '11'),
        ('both_vs_neither', '00', '11')):
        differences = {metric: [by_arm[base][i][metric] - by_arm[candidate][i][metric]
                                for i in range(len(rounds))]
                       for metric in ('ready', 'first')}
        differences['tps'] = [by_arm[candidate][i]['tps'] - by_arm[base][i]['tps']
                              for i in range(len(rounds))]
        comparisons[label] = {metric: {'per_round': series,
                                        'median': statistics.median(series),
                                        'positive_rounds': sum(x > 0 for x in series)}
                              for metric, series in differences.items()}
    interaction = [(by_arm['10'][i]['ready'] + by_arm['01'][i]['ready']
                    - by_arm['11'][i]['ready'] - by_arm['00'][i]['ready'])
                   for i in range(len(rounds))]
    return {'arms': arm_stats, 'paired_effects': comparisons,
            'ready_synergy_seconds': {'per_round': interaction,
                                       'median': statistics.median(interaction)}}


def main(output):
    assert Path.cwd().resolve() == ROOT.resolve() and not output.exists()
    bench.LEASE = LEASE
    bench.allocation()
    output.mkdir(parents=True)
    started_identity = identity()
    (output / 'identity_start.json').write_text(json.dumps(started_identity, indent=2))
    original = bench.command_and_env
    first_prompt = 'Summarize how a persistent CUDA Graph can shorten inference startup. ' * 4
    prompts = [f'Explain inference runtime stage {i} and its CUDA Graph lifecycle. ' * 4
               for i in range(4)]
    rounds = []
    for index, order in enumerate(ORDERS):
        round_dir = output / f'round_{index:02d}'
        round_dir.mkdir()
        results = {}
        for arm in order:
            def command_and_env(kind, directory, foundry_config=None, foundry_mode='load'):
                argv, env, cwd = original(kind, directory, foundry_config, foundry_mode)
                argv[argv.index('--config') + 1] = str(CONFIGS[arm])
                env.update(COMMON)
                if arm[0] == '1':
                    env['EMBER_MODEL_META_PREWARM'] = '1'
                if arm[1] == '1':
                    env['EMBER_EXACT_CUTE_NORM'] = '1'
                (directory / 'phase_env.json').write_text(json.dumps({k: env.get(k) for k in (
                    'CUDA_VISIBLE_DEVICES', *COMMON, 'EMBER_MODEL_META_PREWARM',
                    'EMBER_EXACT_CUTE_NORM')}, indent=2))
                return argv, env, cwd
            bench.command_and_env = command_and_env
            result = bench.run_arm('ember', round_dir / arm, first_prompt, prompts)
            assert result['passed'] and result['load_capture_calls'] == [0] * 4
            results[arm] = result
            assert identity()['hashes'] == started_identity['hashes']
            print(json.dumps({'round': index, 'arm': arm, **values(result)}), flush=True)
        reference = results['00']
        assert all(results[arm]['first']['text'] == reference['first']['text']
                   for arm in CONFIGS)
        assert all([r['text'] for r in results[arm]['four']['requests']] ==
                   [r['text'] for r in reference['four']['requests']] for arm in CONFIGS)
        assert all(results[arm]['ready_memory_mib'] == reference['ready_memory_mib'] and
                   results[arm]['after_memory_mib'] == reference['after_memory_mib']
                   for arm in CONFIGS)
        rounds.append({'index': index, 'order': order, 'results': results})
        (output / 'progress.json').write_text(json.dumps({'completed_rounds': len(rounds),
            'rounds': rounds}, indent=2))
    finished_identity = identity()
    assert finished_identity['hashes'] == started_identity['hashes']
    assert finished_identity['diff_sha256'] == started_identity['diff_sha256']
    (output / 'identity_end.json').write_text(json.dumps(finished_identity, indent=2))
    (output / 'analysis.json').write_text(json.dumps(analysis(rounds), indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
