"""Fresh SAVE qualification, then one LOAD startup/throughput measurement on h20."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from experiments.compare_native_engines import PROMPTS, wave, stop
from experiments.native_tp_decode_check import wait_ready
from experiments.native_tp_throughput_check import serve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--saved', type=Path, help='reuse an already qualified SAVE result directory')
    parser.add_argument('--save-only', action='store_true', help='qualify SAVE before a controlled LOAD comparison')
    parser.add_argument('--borrow-reduce-output', action='store_true')
    parser.add_argument('--validation-only', action='store_true', help='no formal performance request')
    parser.add_argument('--first-request', action='store_true', help='observe cold request before diagnostics')
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--mode', default='load')
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--port', type=int, default=31979)
    args = parser.parse_args()
    args.max_batch, args.baseline_arm = 64, False
    args.decode_fastpath = args.decode_fusion = True
    if args.serve:
        return serve(args)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1]
    reference = json.loads((args.reference/'candidate-load/diagnostics.json').read_text())
    previous = json.loads((args.reference/'summary.json').read_text())
    old_arm = next(a for a in previous['arms'] if a['label'] == 'candidate-load')
    expected_tokens = old_arm['warmup']['requests'][0]['tokens']
    archive = root/'archive'
    if args.saved:
        saved_summary = json.loads((args.saved/'summary.json').read_text())
        saved = next(a for a in saved_summary['arms'] if a['mode'] == 'save')
        assert saved['passed'] and saved['warmup']['requests'][0]['tokens'] == expected_tokens
        archive = args.saved/'archive'
    summary = {'hostname': socket.gethostname(), 'input_tokens': 25, 'output_tokens': 32,
               'concurrency': 1, 'buckets': [1,2,4,8,16,32,64], 'arms': [],
               'measurement': 'h20 localhost SSE perf_counter; Popen to health Ready',
               'reference': str(args.reference), 'historical_reference_arm': old_arm}
    if args.saved:
        summary['qualified_save'] = str(args.saved)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    modes = ('load',) if args.saved else (('save',) if args.save_only else ('save', 'load'))
    for mode in modes:
        directory = root/mode
        directory.mkdir()
        env = {k:v for k,v in os.environ.items() if not k.startswith('EMBER_')
               and k not in ('LD_PRELOAD', 'FOUNDRY_MODE')}
        env.update(PYTHONPATH=str(source)+os.pathsep+env.get('PYTHONPATH',''),
                   OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1')
        command = [sys.executable, str(Path(__file__).resolve()), '--serve', '--model', args.model,
                   '--output', str(directory), '--mode', mode, '--archive', str(archive),
                   '--port', str(args.port)]
        if args.borrow_reduce_output:
            command.append('--borrow-reduce-output')
        record = {'mode': mode, 'command': command}
        summary['arms'].append(record)
        process = None
        try:
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(('127.0.0.1', args.port))
            with (directory/'server.log').open('w') as log:
                start = time.perf_counter()
                process = subprocess.Popen(command, cwd=source, env=env, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
                url = f'http://127.0.0.1:{args.port}'
                record['startup_seconds'] = wait_ready(process, url, start)
                if args.first_request:
                    record['first_request'] = wave(url, 'ember', PROMPTS['long'], 1, 32)
                    assert record['first_request']['requests'][0]['tokens'] == expected_tokens
                with urlopen(url+'/validate', timeout=180) as response:
                    checks = json.load(response)
                for key in ('teacher','chunk','split'):
                    assert checks[key] == reference[key], f'{mode} {key} logits changed'
                record['logits_exact_historical'] = True
                record['graph_checks'] = checks['graphs']
                # Exercise scratch reuse through repeated cross-bucket switches.
                with urlopen(url+'/validate', timeout=180) as response:
                    repeated = json.load(response)
                assert repeated == checks, 'repeated graph/prefill outputs changed'
                record['warmup'] = wave(url, 'ember', PROMPTS['long'], 1, 32)
                assert record['warmup']['requests'][0]['tokens'] == expected_tokens
                record['manifest_groups'] = []
                for rank in range(4):
                    manifest = json.loads((archive/f'rank_{rank}/graph_manifest.json').read_text())
                    groups = manifest['topology_groups']
                    assert len(groups) < 7, 'no cross-bucket template reuse'
                    record['manifest_groups'].append([
                        {'template': g['template'], 'members': g['members']} for g in groups])
                if mode == 'load':
                    startup = json.loads((directory/'startup.json').read_text())
                    assert all(r['cuda_capture_calls']==0 for r in startup['execution']['rank_startup'])
                    for rank in range(4):
                        text = (directory/f'workers/rank_{rank}.log').read_text()
                        assert not any('setting ' in line and 'failed:' in line
                                       for line in text.splitlines()), 'function attribute restore failed'
                        stage = startup['execution']['rank_startup'][rank]['graph_materialize']
                        assert stage['warmup_forward_calls'] == 0
                        assert set(stage['bucket_restored_seconds']) == {'1','2','4','8','16','32','64'}
                        assert 'exec pool prewarm finished before Phase 2' in text
                    if not args.validation_only:
                        record['measurement'] = wave(url, 'ember', PROMPTS['long'], 1, 32)
                        assert record['measurement']['requests'][0]['tokens'] == expected_tokens
                record['passed'] = True
                print(f'{mode}: startup={record["startup_seconds"]:.3f}s passed', flush=True)
        finally:
            if process is not None:
                stop(process)
            (root/'summary.json').write_text(json.dumps(summary, indent=2))
    summary['passed'] = True
    (root/'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
