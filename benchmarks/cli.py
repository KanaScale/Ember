import argparse
import json
from pathlib import Path

from .core import prepare, plan
from .report import summarize


def main():
    parser = argparse.ArgumentParser(description='Unified OpenAI serving benchmark; preparation is CPU-only')
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--fixture', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    for name in ('plan', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--prepared', type=Path, required=True)
        p.add_argument('--target', required=True)
        p.add_argument('--scenario', required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--aiperf', default='aiperf')
        if name == 'run':
            p.add_argument('--execute', action='store_true')
            p.add_argument('--allocation-id')
            p.add_argument('--server-manifest', type=Path)
    p = sub.add_parser('summarize')
    p.add_argument('--runs', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('cpu-smoke')
    p.add_argument('--aiperf', required=True)
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        value = prepare(args.suite, args.fixture, args.output)
    elif args.action in ('plan', 'run'):
        value = plan(args.prepared, args.target, args.scenario, args.output, args.aiperf)
        if args.action == 'run' and args.execute:
            from .runner import execute
            value = execute(value, args.output, allocation_id=args.allocation_id, server_manifest=args.server_manifest)
    elif args.action == 'cpu-smoke':
        from .mock import smoke
        value = smoke(args.aiperf, args.tokenizer, args.output)
    else:
        value = summarize(args.runs, args.output)
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
