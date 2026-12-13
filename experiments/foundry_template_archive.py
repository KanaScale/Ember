"""CPU preparation/materialization for the captured-binding Foundry bridge."""
import argparse
import json
from pathlib import Path
import time

from ember.research.foundry_template_archive import pack, materialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('pack', 'materialize'))
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mode', choices=('template', 'baseline'), default='template')
    parser.add_argument('--codec', choices=('zstd', 'zlib'), default='zstd')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('report must be new')
    started = time.perf_counter()
    result = pack(args.source, args.output, args.mode, args.codec) if args.operation == 'pack' else materialize(args.source, args.output)
    result['wall_seconds'] = time.perf_counter() - started
    args.report.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
