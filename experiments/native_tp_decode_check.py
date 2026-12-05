"""Qualify the opt-in group before its first performance request.

Run through native_tp_job under a current scheduler allocation. All timing is
local to h20. Fresh archives and separate processes are used for both variants.
"""
import argparse
import hashlib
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
from experiments.native_tp_throughput_check import compare, serve


def wait_ready(process, url, start):
    while True:
        if process.poll() is not None or time.perf_counter()-start > 240:
            raise RuntimeError('server did not become ready')
        try:
            with urlopen(url+'/health',timeout=1) as response:
                if response.status == 200:
                    return time.perf_counter()-start
        except OSError:
            pass
        time.sleep(0.05)


def sglang_reference(baseline, root):
    """Fresh LOAD measurement using the qualified seven-bucket SAVE artifact."""
    previous = json.loads((baseline/'summary.json').read_text())
    saved = next(a for a in previous['arms'] if a['engine']=='sglang' and a['mode']=='save')
    loaded = next(a for a in previous['arms'] if a['engine']=='sglang' and a['mode']=='load')
    provenance = json.loads((baseline/'provenance.json').read_text())['files']
    # The native Ember runtime is intentionally different; inspect each actual SG file.
    actual = {name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in provenance
              if '/sglang-foundry-dep-' in name or '/sglang-tp4-pull/' in name}
    assert actual and all(sha==provenance[name] for name,sha in actual.items()), 'SGLang baseline changed'
    directory = root/'sglang-load'
    directory.mkdir()
    (directory/'source-sha256.json').write_text(json.dumps(actual,indent=2))
    env = {k:v for k,v in os.environ.items() if not k.startswith('EMBER_') and k not in ('LD_PRELOAD','FOUNDRY_MODE')}
    env.update(loaded['environment'])
    env.update(OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1',SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION='0',
               SGLANG_ENABLE_PCIE_IPC_ALLREDUCE='0',TORCHDYNAMO_DISABLE='1',
               SGLANG_JIT_DEEPGEMM_PRECOMPILE='0',NVSHMEM_DISABLE_NCCL='1',
               NCCL_IB_DISABLE='1',NVSHMEM_REMOTE_TRANSPORT='none')
    command = loaded['command']
    port = int(command[command.index('--port')+1])
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        probe.bind(('127.0.0.1',port))
    process = None
    try:
        with (directory/'server.log').open('w') as log:
            start = time.perf_counter()
            process = subprocess.Popen(command,env=env,cwd=Path(env['PYTHONPATH'].split(os.pathsep)[0]).parent,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            url = f'http://127.0.0.1:{port}'
            record = {'label':'sglang-load','command':command,'baseline':str(baseline),
                      'startup_seconds':wait_ready(process,url,start)}
            record['warmup'] = wave(url,'sglang',PROMPTS['long'],1,32)
            expected = saved['warmup']['requests'][0]['tokens']
            assert record['warmup']['requests'][0]['tokens']==expected
            text = (directory/'server.log').read_text(errors='replace')
            assert 'Loaded 7 SGLang graphs' in text and '[Ember TP4 LOAD guard]' in text
            assert 'cuda-graph persistence disabled, continuing natively' not in text
            record['measurement'] = wave(url,'sglang',PROMPTS['long'],1,32)
            assert record['measurement']['requests'][0]['tokens']==expected
            record['passed'] = True
            return record
    finally:
        if process is not None:
            stop(process)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--oracle', type=Path, required=True)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--decode-fastpath', action='store_true')
    parser.add_argument('--decode-fusion', action='store_true')
    parser.add_argument('--mode', default='native')
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--port', type=int, default=31978)
    parser.add_argument('--sglang-baseline', type=Path,
                        help='qualified load-engine-seven-20261204 result directory')
    args = parser.parse_args()
    args.max_batch, args.baseline_arm = 64, False
    if args.serve:
        return serve(args)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1]
    oracle = json.loads(args.oracle.read_text())
    from transformers import AutoTokenizer
    tokens = AutoTokenizer.from_pretrained(args.model, local_files_only=True).encode(
        PROMPTS['long'], add_special_tokens=True)
    assert len(tokens) == 25 and tokens == oracle['tokens'], 'oracle prompt mismatch'
    paths = [*source.joinpath('ember').rglob('*.py'), Path(__file__),
             source/'experiments/native_tp_throughput_check.py', source/'experiments/compare_native_engines.py']
    (root/'source-sha256.json').write_text(json.dumps({str(p.relative_to(source)):
        hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, indent=2))
    summary = {'hostname': socket.gethostname(), 'input_tokens': 25, 'output_tokens': 32,
               'concurrency': 1, 'buckets': [1,2,4,8,16,32,64], 'arms': []}
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    references = {}
    # No candidate timing until native/SAVE/LOAD numerical and output checks pass.
    for fast, mode in ((False,'load'), (True,'native'), (True,'save'), (True,'load')):
        label = ('candidate' if fast else 'baseline') + '-' + mode
        directory = root/label
        directory.mkdir()
        baseline_source = Path('/home/kanascale/Ember/experiments/runs/fastpath-gpu-20261204/source')
        arm_source = source if fast else baseline_source
        archive = root/'candidate-archive' if fast else baseline_source.parent/'results/candidate-archive'
        env = {k:v for k,v in os.environ.items() if not k.startswith('EMBER_') and k not in ('LD_PRELOAD','FOUNDRY_MODE')}
        env.update(PYTHONPATH=str(arm_source)+os.pathsep+env.get('PYTHONPATH',''), OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1')
        script = Path(__file__).resolve() if fast else arm_source/'experiments/native_tp_fastpath_check.py'
        command = [sys.executable, str(script), '--serve', '--model', args.model,
                   '--output', str(directory), '--mode', mode, '--archive', str(archive),
                   '--oracle', str(args.oracle), '--port', str(args.port)]
        command.append('--decode-fastpath')
        if fast:
            command.append('--decode-fusion')
        record = {'label': label, 'mode': mode, 'command': command}
        summary['arms'].append(record)
        process = None
        try:
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                probe.bind(('127.0.0.1',args.port))
            with (directory/'server.log').open('w') as log:
                start = time.perf_counter()
                process = subprocess.Popen(command, cwd=arm_source, env=env, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
                url = f'http://127.0.0.1:{args.port}'
                record['startup_seconds'] = wait_ready(process,url,start)
                with urlopen(url+'/validate',timeout=180) as response:
                    checks = json.load(response)
                record['independent_fp32'] = {name: compare(checks[name], oracle['logits'])
                                               for name in ('teacher','chunk','split')}
                record['split_vs_chunk'] = compare(checks['split'], checks['chunk'])
                record['warmup'] = wave(url,'ember',PROMPTS['long'],1,32)
                generated = record['warmup']['requests'][0]['tokens']
                if fast in references:
                    assert generated == references[fast], 'mode output differs'
                else:
                    references[fast] = generated
                if mode == 'load':
                    startup = json.loads((directory/'startup.json').read_text())
                    assert all(r['cuda_capture_calls']==0 for r in startup['execution']['rank_startup'])
                    record['measurement'] = wave(url,'ember',PROMPTS['long'],1,32)
                    assert record['measurement']['requests'][0]['tokens']==generated
                record['passed'] = True
        finally:
            if process is not None:
                stop(process)
            (root/'summary.json').write_text(json.dumps(summary,indent=2))
    summary['candidate_tokens_equal_baseline'] = references[True]==references[False]
    if args.sglang_baseline:
        summary['arms'].append(sglang_reference(args.sglang_baseline.resolve(),root))
    summary['passed'] = True
    (root/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
