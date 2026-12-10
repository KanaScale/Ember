"""Verify that each default-on startup switch can be disabled independently."""
import json
from pathlib import Path
import sys

import runtime_four_startup_metrics as bench


ROOT = bench.ROOT
bench.LEASE = 'r_290e9b0996604babaf0c69b75679336e'
COMMON = dict(EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_CPU_THREADS='8',
              EMBER_WEIGHT_TRANSFER_OVERLAP='1', EMBER_MODEL_STAGE_PROFILE='1')


def main(output):
    assert Path.cwd().resolve() == ROOT.resolve() and not output.exists()
    bench.allocation()
    output.mkdir(parents=True)
    original = bench.command_and_env
    default = json.loads((ROOT / 'experiments/runs/runtime-fixed-startup-default-20261210'
                          / 'load/summary.json').read_text())
    first_prompt = 'Summarize how a persistent CUDA Graph can shorten inference startup. ' * 4
    prompts = [f'Explain inference runtime stage {i} and its CUDA Graph lifecycle. ' * 4
               for i in range(4)]
    rows = {}
    for name in ('meta-off', 'exact-off'):
        def environment(arm, directory, foundry_config=None, foundry_mode='load'):
            argv, env, cwd = original(arm, directory, foundry_config, foundry_mode)
            env.update(COMMON)
            if name == 'meta-off':
                argv[argv.index('--config') + 1] = str(ROOT / 'experiments/runs'
                    / 'runtime-fixed-startup-default-20261210/load-config.json')
                env['EMBER_MODEL_META_PREWARM'] = '0'
            else:
                env['EMBER_EXACT_CUTE_NORM'] = '0'
            (directory / 'phase_env.json').write_text(json.dumps({k: env.get(k)
                for k in ('CUDA_VISIBLE_DEVICES', *COMMON, 'EMBER_MODEL_META_PREWARM',
                          'EMBER_EXACT_CUTE_NORM', 'EMBER_EARLY_CUDA_INIT')}, indent=2))
            return argv, env, cwd
        bench.command_and_env = environment
        row = bench.run_arm('ember', output / name, first_prompt, prompts)
        startup = json.loads((output / name / 'evidence/startup.json').read_text())
        meta_present = ['model_meta_prewarm' in r['stages']
                        for r in startup['execution']['rank_startup']]
        assert meta_present == ([False] * 4 if name == 'meta-off' else [True] * 4)
        assert row['first']['text'] == default['first']['text']
        assert [r['text'] for r in row['four']['requests']] == [
            r['text'] for r in default['four']['requests']]
        assert row['ready_memory_mib'] == default['ready_memory_mib']
        assert row['after_memory_mib'] == default['after_memory_mib']
        rows[name] = {'ready_seconds': row['startup_seconds'],
                      'first_seconds': row['first']['seconds'],
                      'four_tps': row['four']['tokens_per_second'],
                      'meta_prewarm': meta_present,
                      'capture_calls': row['load_capture_calls']}
        print(json.dumps({'arm': name, **rows[name]}), flush=True)
    (output / 'comparison.json').write_text(json.dumps({'passed': True,
        'results': rows}, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
