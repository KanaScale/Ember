"""Single cold C64 LOAD pair: reinvest device headroom in physical KV capacity."""
import argparse
from dataclasses import fields
import datetime
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from benchmarks.core import ROOT, digest, read, write, prepare, plan
from benchmarks.memory import MemorySampler, summarize_memory
from benchmarks.runner import execute, verify_lease
from benchmarks.report import normalize
from benchmarks.stream_audit import audit_stream
from ember.distributed.config import ParallelConfig


def source_identity(cfg, archive, legacy):
    files = sorted(p for folder in ('ember', 'benchmarks') for p in (ROOT/folder).rglob('*.py'))
    files += [ROOT/'experiments/kv_capacity_probe.py']
    return {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'source': {str(p.relative_to(ROOT)): digest(p) for p in files},
            'runtime_model': legacy.identity(cfg),
            'archive': {str(p.relative_to(archive)): digest(p) for p in
                        [archive/'complete.json', *sorted(archive.glob('rank_*/ember.json'))]}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparison-config', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--allocation-id', required=True)
    p.add_argument('--gpus', type=int, nargs=4, required=True)
    p.add_argument('--aiperf', required=True)
    a = p.parse_args()
    if ROOT != Path('/home/kanascale/Ember').resolve():
        p.error('Use the canonical h20 worktree')
    sys.path.insert(0, str(ROOT/'experiments'))
    import three_way_metrics as legacy
    from transformers import AutoTokenizer
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGALRM, stop)
    allocation = verify_lease(a.allocation_id, a.gpus)
    lease = next(x for x in allocation['my_allocations'] if x['id'] == a.allocation_id)
    remaining = (datetime.datetime.fromisoformat(lease['end']) - datetime.datetime.fromisoformat(allocation['now'])).total_seconds()
    if remaining < 300:
        raise RuntimeError('Need at least five minutes of allocation for the pair and cleanup')
    signal.alarm(int(min(1800, remaining-60)))
    cfg = read(a.comparison_config)
    cfg['gpus'] = a.gpus
    archive = a.archive.resolve()
    contract = read(archive/'complete.json')['identity']['configuration']
    tp = {k: v for k, v in contract.items() if k in {f.name for f in fields(ParallelConfig)}}
    tp.update(model=cfg['model'], mode='load', archive=str(archive), prefill_token_relay=True,
              admission_window_ms=4, mixed_forward=True, batch_token_budget=2048)
    assert tp['device_memory_budget_mib'] == 24576
    assert ParallelConfig(**tp).compatibility() == contract
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write(out/'allocation.json', allocation)
    suite = read(ROOT/'benchmarks/configs/core.json')
    suite['gpus'] = a.gpus
    suite['slo_ms'] = {}  # This capacity experiment does not reuse the short-C16 SLO.
    suite['scenarios'] = [dict(name='kv_capacity_c64', case='long_prefill_c64', load='concurrency',
                               concurrency=64, requests=64, cache='cold', output_tokens=1024)]
    write(out/'suite.json', suite)
    prepare(out/'suite.json', Path(cfg['historical_fixture']), out/'prepared')
    case = next(c for c in read(cfg['historical_fixture'])['cases'] if c['name'] == 'long_prefill_c64')
    historical = read(Path(cfg['output'])/'runs/p0-long_prefill_c64-ember/summary.json')['measurement']['requests']
    references = {prompt['text']: row['tokens'] for prompt, row in zip(case['prompts'], historical)}
    tokenizer = AutoTokenizer.from_pretrained(cfg['model'], local_files_only=True)
    reference_text = {prompt: tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                      for prompt, ids in references.items()}
    expected_prompts = set(reference_text)
    assert len(expected_prompts) == 64
    baseline_outputs = None
    results = {}
    for arm, budget in [('baseline', 0), ('candidate', 32768)]:
        verify_lease(a.allocation_id, a.gpus)
        if legacy.gpu_processes(a.gpus):
            raise RuntimeError('Allocated GPUs already have processes')
        directory = out/arm
        directory.mkdir()
        identity = source_identity(cfg, archive, legacy)
        write(directory/'identity-before.json', identity)
        for name, cmd in [('git-status.txt', ['git', 'status', '--short']),
                          ('source.patch', ['git', 'diff', '--binary'])]:
            (directory/name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
        tp['load_device_memory_budget_mib'] = budget
        assert ParallelConfig(**tp).compatibility() == contract
        write(directory/'tp-config.json', tp)
        env = legacy.environment(cfg, 'ember')
        env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, a.gpus))
        url = suite['targets']['ember']['url']
        cmd = [cfg['ember_python'], '-m', 'benchmarks.ember_server', '--config', str(directory/'tp-config.json'),
               '--model-name', suite['model'], '--port', url.rsplit(':', 1)[1], '--ignore-eos',
               '--allocation-id', a.allocation_id, '--evidence-dir', str(directory/'load-evidence'),
               '--gpus', *map(str, a.gpus)]
        manifest = dict(framework='ember', revision=identity['commit'], model=suite['model'], gpus=a.gpus,
                        args=cmd, fresh_process=True, dedicated=True, mode='load', purpose='kv-capacity')
        write(directory/'server.json', manifest)
        write(directory/'command.json', {'argv': cmd, 'env': {k: env.get(k) for k in
              ('CUDA_VISIBLE_DEVICES', 'PYTHONPATH', 'LD_LIBRARY_PATH', 'EMBER_BLAS_WORKSPACE_LIBRARY')}})
        proc = None
        memory = MemorySampler(a.gpus)
        before = memory.sample()
        try:
            with (directory/'server.log').open('w') as log:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                write(directory/'process.json', {'pid': proc.pid})
                legacy.wait_ready(proc, url, 'ember')
                startup = read(directory/'load-evidence/startup.json')
                assert all(r['capture_calls'] == r['cuda_capture_calls'] == 0 for r in startup['execution']['rank_startup'])
                ready = memory.sample()
                memory.start()
                planned = plan(out/'prepared', 'ember', 'kv_capacity_c64', directory/'client', a.aiperf)
                execute(planned, directory/'client', allocation_id=a.allocation_id, server_manifest=directory/'server.json')
                raw = [json.loads(s) for s in (directory/'client/measure/profile_export_raw.jsonl').read_text().splitlines()]
                last = max(r['responses'][-1]['perf_ns'] for r in raw)
                time.sleep(max(0, (last+3_100_000_000-time.perf_counter_ns())/1e9))
                assert not memory.errors, memory.errors
                write(directory/'memory.json', summarize_memory(list(memory.rows), raw, before, ready))
                outputs, checks = {}, []
                for r in raw:
                    audit = audit_stream(r, 1024)
                    assert not audit['errors'], audit['errors']
                    prompt, text = r['payload']['prompt'], audit['text']
                    assert prompt not in outputs
                    ids = tokenizer.encode(text, add_special_tokens=False)
                    outputs[prompt] = dict(text=text, retokenized_ids=ids)
                    checks.append(dict(prompt=prompt, tokens=len(ids), historical_prefix=text.startswith(reference_text[prompt]),
                                       matches_baseline=baseline_outputs is None or outputs[prompt] == baseline_outputs[prompt]))
                assert set(outputs) == expected_prompts
                write(directory/'outputs.json', outputs)
                write(directory/'output-check.json', checks)
                assert all(c['historical_prefix'] and c['matches_baseline'] for c in checks), 'Output validation failed; inspect evidence'
                if baseline_outputs is None:
                    baseline_outputs = outputs
                result = normalize(directory/'client/measure/profile_export_aiperf.json', planned)
                assert result['validated'], result['validation_errors']
                results[arm] = result
                print(json.dumps({'arm': arm, 'throughput': result['usage_output_tokens_per_second'],
                                  'metrics': result['metrics']}), flush=True)
        finally:
            try:
                memory.stop(directory/'memory-samples.jsonl')
            finally:
                if proc is not None:
                    legacy.stop_server(proc, a.gpus, set())
            after = source_identity(cfg, archive, legacy)
            write(directory/'identity-after.json', after)
            write(directory/'cleanup.json', {'gpu_processes': legacy.gpu_processes(a.gpus)})
            assert after == identity, 'Source or archive changed during measurement'
    write(out/'results.json', results)


if __name__ == '__main__':
    main()
