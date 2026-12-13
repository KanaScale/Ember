"""Check the canonical server environment; optionally run one short TP4 wave per arm."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import three_way_metrics as metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments/three_way_metrics.example.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', action='store_true', help='Validate allocation, then run native SG and two LOAD arms')
    args = parser.parse_args()
    cfg = metrics.config(args.config)
    if Path(cfg['ember_source']).resolve() != ROOT:
        raise ValueError('ember_source must be this worktree')
    if cfg.get('borrowed_gpu_permission'):
        raise ValueError('Use a current scheduler allocation')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg = dict(cfg, output=str(output))
    metrics.write(output / 'config.json', cfg)
    before = metrics.identity(cfg)
    metrics.write(output / 'identity-before.json', before)
    metrics.write(output / 'stock-check.json', metrics.verify_stock(cfg))
    for name, command in [('head.txt', ['rev-parse', 'HEAD']), ('status.txt', ['status', '--short']),
                          ('worktree.patch', ['diff', '--binary', 'HEAD'])]:
        (output / name).write_bytes(subprocess.check_output(['git', '-C', str(ROOT), *command]))
    probe = "import json,sys,torch,ember,foundry; from ember.resources.workspace_plan import qualified_backend_files; print(json.dumps(dict(python=sys.executable,torch=torch.__version__,ember=ember.__file__,foundry=foundry.__file__,qualified_backend_files=qualified_backend_files())))"
    env = metrics.environment(cfg, 'ember')
    env['CUDA_VISIBLE_DEVICES'] = ''
    result = subprocess.check_output([cfg['ember_python'], '-c', probe], cwd=ROOT, env=env, text=True)
    probe_result = json.loads(result)
    assert Path(probe_result['ember']).resolve() == ROOT / 'ember/__init__.py'
    assert probe_result['qualified_backend_files']
    metrics.write(output / 'environment.json', probe_result)
    if not args.gpu:
        print(json.dumps({'passed': True, 'gpu_checked': False, 'output': str(output)}))
        return
    runs = ROOT / 'experiments/runs'
    archives = {'ember-archive': runs / 'decode-prepare-20261208/results/ember-archive',
                'sglang-archive': runs / 'three-way-metrics-20261208e/results/sglang-archive'}
    for name, path in archives.items():
        if not path.is_dir():
            raise FileNotFoundError(path)
        (output / name).symlink_to(path.resolve(), target_is_directory=True)
    (output / 'foundry.toml').write_text('base_addr = 0x600000000000\nregion_size = "256GB"\nworkspace_root = "' + str(output / 'sglang-archive') + '"\n')
    fixture = json.loads((runs / 'three-way-metrics-20261208e/results/fixture.json').read_text())
    case = next(c for c in fixture['cases'] if c['name'] == 'short_decode')
    created_claims = []
    results = {}
    try:
        for arm in metrics.ARMS:
            state, lease = metrics.allocation(cfg, created_claims)
            metrics.write(output / ('allocation-' + arm + '.json'), {'state': state, 'lease': lease})
            if metrics.gpu_processes(cfg['gpus']):
                raise RuntimeError('Allocated GPUs have running processes')
            mode = 'native' if arm == 'sglang_plain' else 'load'
            results[arm] = metrics.run_one(cfg, arm, mode, 'check-' + arm, case)
        reference = results['sglang_plain']['measurement']['requests'][0]['tokens']
        assert all(row['measurement']['requests'][0]['tokens'] == reference for row in results.values())
        after = metrics.identity(cfg)
        metrics.write(output / 'identity-after.json', after)
        assert before == after
        metrics.write(output / 'summary.json', {'passed': True, 'gpu_checked': True,
            'token_count': len(reference), 'output_equal': True,
            'startup_seconds': {arm: row['startup_seconds'] for arm, row in results.items()}})
        print((output / 'summary.json').read_text())
    finally:
        remaining = metrics.gpu_processes(cfg['gpus'])
        released = []
        if not remaining:
            for claim in created_claims:
                subprocess.run(['scheduler', 'claim', 'release', claim], check=True)
                released.append(claim)
        metrics.write(output / 'cleanup.json', {'gpu_processes': remaining,
            'created_claims': created_claims, 'released_claims': released, 'reserves_cancelled': []})


if __name__ == '__main__':
    main()
