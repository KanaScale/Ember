"""Paired Ember LOAD, same cold C64 fixture and graph archive, two physical KV limits."""
from datetime import datetime
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from benchmarks.core import ROOT, digest, plan, read, write
from benchmarks.memory import MemorySampler, summarize_memory
from benchmarks.runner import execute, verify_lease
from benchmarks.stream_audit import audit_stream
from ember.distributed.config import ParallelConfig, model_identity, validate_archive
from experiments.three_way_metrics import gpu_processes, stop_server, wait_ready

GPUS = [4, 5, 6, 7]
RUNS = ROOT / 'experiments/runs'
BASE = RUNS / 'runtime-fixed-startup-default-20261210'
ARCHIVE = BASE / 'archive'
FIXTURE = RUNS / 'fixed-memory-matrix-20261209'
RUNTIME = RUNS / 'restore-native-pipeline-20261204/runtime-v4'
BLAS = RUNS / 'blas-workspace-20261206/native-v2/ember_blas_workspace.so'
PYTHON = '/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python'
AIPERF = '/data/nvme2/kanascale/envs/ember-benchmark/bin/aiperf'
FLAGS = dict(EMBER_NONFUSED_INIT_PLAN='1', EMBER_PREFILL_INIT_PLAN='1',
             EMBER_TOKENIZER_OVERLAP='1', EMBER_WEIGHT_TRANSFER_OVERLAP='1',
             EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_CPU_THREADS='8',
             EMBER_MODEL_META_PREWARM='1', EMBER_EXACT_CUTE_NORM='1',
             EMBER_EARLY_CUDA_INIT='1', EMBER_BLAS_WORKSPACE_LIBRARY=str(BLAS))
MIB = 2**20


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True)


def identity(model):
    files = [Path(__file__), ROOT/'experiments/three_way_metrics.py', BLAS,
             BASE/'load-config.json', FIXTURE/'prepared/long_c64.jsonl',
             FIXTURE/'reference-outputs.json', model/'config.json', model/'model.safetensors.index.json']
    for tree in (ROOT/'ember', ROOT/'benchmarks', RUNTIME/'foundry'):
        files.extend(p for p in tree.rglob('*') if p.suffix in ('.py', '.so'))
    files.extend(p for p in ARCHIVE.rglob('*') if p.is_file())
    return dict(commit=git('rev-parse', 'HEAD').strip(), status=git('status', '--short'),
                sha256={str(p): digest(p) for p in sorted(files)})


def unit(folder, lease, groups, cfg, baseline, *, load_budget_mib=None):
    folder.mkdir()
    state = verify_lease(lease, GPUS)
    write(folder/'allocation.json', state)
    allocation = next(a for a in state['my_allocations'] if a['id'] == lease)
    remaining = (datetime.fromisoformat(allocation['end']) - datetime.fromisoformat(state['now'])).total_seconds()
    assert remaining > 300 and not gpu_processes(GPUS)
    # Existing LOAD budget only binds physical KV slabs. Target the middle of each
    # 32 MiB interval based on the qualified 17621 MiB non-KV snapshot.
    config = dict(cfg, load_device_memory_budget_mib=load_budget_mib or 17636 + 32 * groups)
    write(folder/'config.json', config)
    validate_archive(ARCHIVE, dict(configuration=ParallelConfig(**config).compatibility(), model=model_identity(cfg['model'])))
    planned = plan(FIXTURE/'prepared', 'ember', 'long_c64', folder/'client', AIPERF)
    planned['gpus'] = GPUS
    assert planned['expected_requests'] == 128 and planned['load']['concurrency'] == 64
    assert set(planned['dataset']['input_lengths']) == {2048} and planned['dataset']['output_tokens'] == 1024
    cmd = [PYTHON, '-m', 'benchmarks.ember_server', '--config', str(folder/'config.json'),
           '--model-name', planned['model'], '--port', planned['url'].rsplit(':', 1)[1],
           '--ignore-eos', '--allocation-id', lease, '--evidence-dir', str(folder/'evidence'),
           '--gpus', *map(str, GPUS)]
    flags = dict(FLAGS, CUDA_VISIBLE_DEVICES='4,5,6,7', OMP_NUM_THREADS='1',
                 PYTHONPATH=f'{ROOT}:{RUNTIME}', LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib',
                 PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    env = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
           and k not in ('LD_PRELOAD', 'PYTHONPATH', 'LD_LIBRARY_PATH')}
    env.update(flags)
    write(folder/'server.json', dict(framework='ember', revision=baseline['commit'], mode='load',
          model=planned['model'], args=cmd, env=flags, gpus=GPUS, fresh_process=True, dedicated=True))
    print('START', groups, time.strftime('%FT%T%z'), flush=True)
    sampler = MemorySampler(GPUS)
    before = sampler.sample()
    sampler.start()
    proc = None
    signal.alarm(int(min(600, remaining-80)))
    try:
        with (folder/'server.log').open('w') as log:
            begin = time.perf_counter_ns()
            proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            write(folder/'process.json', dict(pid=proc.pid, begin_ns=begin))
            wait_ready(proc, planned['url'], 'ember', timeout=150)
            ready_time = time.perf_counter_ns()
            ready = sampler.sample()
            write(folder/'ready.json', dict(begin_ns=begin, ready_ns=ready_time, before=before, ready=ready))
            startup = read(folder/'evidence/startup.json')['execution']
            budget = startup['memory_budget']
            print('READY', groups, (ready_time-begin)/1e9, budget, flush=True)
            assert budget['kv_group_limit'] == groups and budget['kv_budget_bytes'] == groups*32*MIB
            assert len(startup['rank_startup']) == 4
            for rank in startup['rank_startup']:
                assert rank['cuda_capture_calls'] == rank['capture_calls'] == 0
                assert rank['stages']['prefill_warmup_forward_calls'] == rank['graph_materialize']['warmup_forward_calls'] == 0
            execute(planned, folder/'client', allocation_id=lease, server_manifest=folder/'server.json')
            time.sleep(3.2)
    finally:
        signal.alarm(0)
        try:
            sampler.stop(folder/'memory-samples.jsonl')
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    stop_server(proc, GPUS)
            remaining_pids = gpu_processes(GPUS)
            write(folder/'cleanup.json', dict(gpu_processes=remaining_pids, reserve_retained=lease))
            assert not remaining_pids
            after = identity(Path(cfg['model']))
            write(folder/'identity-after.json', after)
            assert after == baseline
    assert not sampler.errors
    raw = [json.loads(line) for line in (folder/'client/measure/profile_export_raw.jsonl').read_text().splitlines()]
    memory = summarize_memory(sampler.rows, raw, before, ready)
    write(folder/'memory.json', memory)
    maximum = max(v['used_bytes'] for r in sampler.rows for v in r['devices'].values())
    assert maximum <= 24 * 2**30
    outputs = {}
    for req in raw:
        audited = audit_stream(req, 1024)
        assert not audited['errors'] and audited['usage']['prompt_tokens'] == 2048
        outputs[req['payload']['prompt']] = audited['text']
    write(folder/'outputs.json', outputs)
    reference = read(FIXTURE/'reference-outputs.json')
    assert len(outputs) == 128 and outputs.keys() == reference.keys()
    final = read(folder/'evidence/final.json')['execution']
    norm = read(folder/'client/normalized.json')
    assert norm['validated'] and len(final['rank_final']) == 4
    hist = final['planned_batch_sizes']
    assert sum(int(k)*n for k,n in hist.items()) == 128*1023
    result = dict(groups=groups, kv_tokens=groups*512-16, ready_s=(ready_time-begin)/1e9,
                  request_peak_mib=max(g['request_peak_bytes'] for g in memory['per_gpu'].values())/MIB,
                  full_peak_mib=maximum/MIB, tps=norm['usage_output_tokens_per_second'],
                  seconds=norm['interval_seconds'], metrics=norm['metrics'], main_batch=int(max(hist,key=hist.get)),
                  admission_deferrals=final['admission_deferrals'], preemptions=final['kv_preemptions'],
                  prefix_hit_tokens=final['prefix_hit_tokens'], batches=hist,
                  historical_mismatches=sum(t != reference[k] for k,t in outputs.items()))
    write(folder/'result.json', result)
    print('DONE', {k:v for k,v in result.items() if k not in ('metrics','batches')}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allocation-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.absolute()
    assert ROOT == Path('/home/kanascale/Ember') and out.parent == RUNS
    out.mkdir()
    def stop(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, signal.SIGALRM, signal.SIGHUP):
        signal.signal(sig, stop)
    os.environ.update(FLAGS)
    cfg = read(BASE/'load-config.json')
    baseline = identity(Path(cfg['model']))
    write(out/'identity-before.json', baseline)
    (out/'source.patch').write_text(git('diff','HEAD','--binary'))
    (out/'git-status.txt').write_text(baseline['status'])
    (out/'driver.txt').write_bytes(Path(__file__).read_bytes())
    deps = "import importlib.metadata as m,json; print(json.dumps({p:m.version(p) for p in ('torch','transformers','flashinfer-python')}))"
    write(out/'dependencies.json', json.loads(subprocess.check_output([PYTHON, '-c', deps], text=True)))
    results = [unit(out/str(g), args.allocation_id, g, cfg, baseline) for g in (193, 168)]
    original, limited = [read(out/str(g)/'outputs.json') for g in (193, 168)]
    write(out/'comparison.json', dict(results=results, mismatches=sum(v!=limited[k] for k,v in original.items())))
    print('PAIR COMPLETE', original == limited, flush=True)


if __name__ == '__main__':
    main()
