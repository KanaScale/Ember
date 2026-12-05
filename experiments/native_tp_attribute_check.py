"""Qualify attribute copying separately, then measure each LOAD path once."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    records = {}
    for name in ('save', 'audit', 'control', 'candidate'):
        env = os.environ.copy()
        env['FOUNDRY_KERNEL_ATTR_COPY'] = '1' if name in ('audit', 'candidate') else '0'
        env['FOUNDRY_KERNEL_ATTR_VERIFY'] = '1' if name == 'audit' else '0'
        env['FOUNDRY_EXEC_POOL_PREWARM_MEMORY'] = '0'
        command = [sys.executable, '-m', 'experiments.native_tp_restore_check',
                   '--model', '/home/kanascale/models/Qwen3-32B',
                   '--reference', str(args.reference), '--output', str(args.output/name)]
        command += ['--save-only'] if name == 'save' else ['--saved', str(args.output/'save')]
        if name == 'audit':
            command.append('--validation-only')
        with (args.output/(name+'.log')).open('w') as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        record = json.loads((args.output/name/'summary.json').read_text())['arms'][0]
        if records:
            assert record['graph_checks'] == records['save']['graph_checks'], name
        records[name] = record
        (args.output/'comparison.json').write_text(json.dumps(records, indent=2))
        print(name, 'passed', flush=True)


if __name__ == '__main__':
    main()
