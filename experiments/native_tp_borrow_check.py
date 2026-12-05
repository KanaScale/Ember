"""One controlled SAVE/LOAD comparison of owned versus borrowed row outputs."""
import argparse
import json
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
    for name in ('control-save', 'candidate-save', 'control-load', 'candidate-load'):
        arm, mode = name.split('-')
        command = [sys.executable, '-m', 'experiments.native_tp_restore_check',
                   '--model', '/home/kanascale/models/Qwen3-32B',
                   '--reference', str(args.reference), '--output', str(args.output/name)]
        if arm == 'candidate':
            command.append('--borrow-reduce-output')
        if mode == 'save':
            command.append('--save-only')
        else:
            command += ['--saved', str(args.output/(arm+'-save'))]
        with (args.output/(name+'.log')).open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        record = json.loads((args.output/name/'summary.json').read_text())['arms'][0]
        if records:
            assert record['graph_checks'] == records['control-save']['graph_checks'], name
        records[name] = record
        (args.output/'comparison.json').write_text(json.dumps(records, indent=2))
        print(name, 'passed', flush=True)


if __name__ == '__main__':
    main()
