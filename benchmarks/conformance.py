"""CPU AIPerf integration: valid, empty and failed native facade streams."""
import argparse
import subprocess
from pathlib import Path
from .core import read, write, plan, prepare
from .mock import smoke, serving
from .runner import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aiperf', required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    positive = smoke(args.aiperf, args.tokenizer, args.output/'valid')
    from transformers import AutoTokenizer
    result = {'valid': positive, 'faults': {}}
    for fault in ('empty', 'error'):
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        with serving(tokenizer) as server:
            def events(prompt, count):
                if fault == 'error':
                    raise RuntimeError('intentional CPU stream failure')
                yield from ()
            server.engine.generate_stream = events
            directory = args.output/fault
            directory.mkdir()
            cfg = read(args.output/'valid/suite.json')
            cfg['targets']['mock']['url'] = f'http://127.0.0.1:{server.server_port}'
            cfg['scenarios'] = [dict(cfg['scenarios'][0], requests=1, concurrency=1, cache='cold')]
            write(directory/'suite.json', cfg)
            prepare(directory/'suite.json', args.output/'valid/fixture.json', directory/'prepared')
            planned = plan(directory/'prepared', 'mock', 'smoke', directory/'run', args.aiperf)
            try:
                execute(planned, directory/'run', cpu_mock=True)
            except (ValueError, RuntimeError, FileNotFoundError, subprocess.CalledProcessError) as exc:
                result['faults'][fault] = {'rejected': True, 'reason': str(exc)}
            else:
                raise AssertionError(f'{fault} stream incorrectly passed')
            if read(directory/'run/run.json')['passed']:
                raise AssertionError('Fault marked passed in persisted run record')
    write(args.output/'conformance.json', result)
    print(result)


if __name__ == '__main__':
    main()
