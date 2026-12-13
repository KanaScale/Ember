"""One qualified short-request interoperability check per existing backend.

Reuse the historical runner's environment, readiness and owned-process cleanup.
This is a protocol check, not a cross-framework performance experiment.
"""
import argparse
import datetime
from dataclasses import fields
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from .core import ROOT, read, write, prepare, plan, digest
from .runner import execute, verify_lease
from .report import summarize
from .stream_audit import audit_stream
from .upstream import native_environment, verify_latest
from .memory import MemorySampler, summarize_memory


def check_outputs(raw, references, tokenizer, output_tokens):
    """Bind unordered response records to the frozen prompts, not arrival order."""
    checks = []
    for record in raw:
        audit = audit_stream(record, output_tokens)
        reference = references[record['payload']['prompt']]
        text = tokenizer.decode(reference, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        checks.append({'request_id': record['metadata']['x_request_id'],
                       'stream_errors': audit['errors'], 'raw_ttft_ms': audit['ttft_ms'],
                       'content_chunks': audit['content_chunks'], 'usage': audit['usage'],
                       'text': audit['text'], 'reference_tokens': reference,
                       'text_matches_reference': audit['text']==text,
                       'retokenized_ids_match_reference': tokenizer.encode(audit['text'],add_special_tokens=False)==reference})
    return checks


def main(default_scenario='short_decode', purpose='protocol-smoke-only'):
    parser = argparse.ArgumentParser(description=__doc__ if purpose=='protocol-smoke-only'
        else 'Single-scenario serving comparison on the canonical h20 worktree')
    parser.add_argument('--comparison-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--aiperf', required=True)
    parser.add_argument('--allocation-id', required=True)
    parser.add_argument('--gpus', type=int, nargs=4, default=[4,5,6,7], help='Authorized TP4 physical GPU group')
    parser.add_argument('--scenario', choices=['short_decode','balanced_c16'], default=default_scenario)
    parser.add_argument('--vllm-python', default='/home/kanascale/ember-baselines/envs/vllm-upstream-0.33.0/bin/python')
    parser.add_argument('--baseline-config', type=Path, default=ROOT/'benchmarks/configs/baselines.json'
                        if purpose=='serving-benchmark' else None)
    parser.add_argument('--historical-baselines', action='store_true', help='Explicitly reproduce the frozen historical baselines')
    parser.add_argument('--sample-memory', action='store_true', help='Sample whole-device NVML memory every 20 ms through requests and 3 seconds afterwards')
    parser.add_argument('--ember-mixed-prefill-tokens', type=int, default=0,
                        help='Candidate runtime mixed prefill budget; 0 preserves qualified policy')
    parser.add_argument('--ember-profile', action='store_true', help='Collect Ember coordinator scheduling and request diagnostics; use a separate diagnostic run')
    parser.add_argument('--ember-batch-token-budget', type=int, default=0,
                        help='Total decode plus prefill tokens per forward; 0 keeps fixed chunks')
    parser.add_argument('--ember-mixed-forward', action='store_true', help='Candidate unified mixed decode/prefill forward')
    parser.add_argument('--ember-admission-window-ms', type=float, default=0,
                        help='Bounded idle admission window; active requests never wait to coalesce')
    parser.add_argument('--ember-archive', type=Path, help='Use a separately committed SAVE archive and its configuration')
    parser.add_argument('--arms', nargs='+', choices=['ember', 'sglang', 'vllm'], default=['ember', 'sglang', 'vllm'])
    args = parser.parse_args()
    if ROOT != Path('/home/kanascale/Ember').resolve():
        parser.error('Run from the canonical h20 worktree')
    def stop(signum, frame): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    sys.path.insert(0, str(ROOT/'experiments'))
    import three_way_metrics as legacy
    from ember.distributed.config import ParallelConfig
    cfg = read(args.comparison_config)
    if args.gpus not in ([0,1,2,3], [4,5,6,7]):
        parser.error('Use one complete TP4 GPU group: 0-3 or 4-7')
    cfg['gpus'] = args.gpus
    upstream = read(args.baseline_config) if args.baseline_config and not args.historical_baselines else None
    upstream_evidence = verify_latest(upstream, args.arms) if upstream else None
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    if upstream_evidence: write(out/'upstream-versions.json', upstream_evidence)
    allocation = verify_lease(args.allocation_id, args.gpus)
    write(out/'allocation.json', allocation)
    lease = next(a for a in allocation['my_allocations'] if a['id']==args.allocation_id)
    remaining = (datetime.datetime.fromisoformat(lease['end']) - datetime.datetime.fromisoformat(allocation['now'])).total_seconds()
    if remaining < 180: raise RuntimeError('Insufficient allocation time for startup and cleanup')
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(int(min(1800, remaining-90)))
    if legacy.gpu_processes(args.gpus):
        raise RuntimeError('Serving GPUs already have processes; do not disturb them')
    source = Path(cfg['output'])
    contract = read(source/'runs/p0-short_decode-ember/configuration.json')['contract']
    archive=args.ember_archive.resolve() if args.ember_archive else source/'ember-archive'
    if args.ember_archive:
        contract=read(archive/'complete.json')['identity']['configuration']
    tp = {k:v for k,v in contract.items() if k in {f.name for f in fields(ParallelConfig)}}
    tp.update(model=cfg['model'], mode='load', archive=str(archive), prefill_token_relay=True)
    tp['mixed_prefill_tokens'] = args.ember_mixed_prefill_tokens
    tp['batch_token_budget'] = args.ember_batch_token_budget
    tp['mixed_forward'] = args.ember_mixed_forward
    tp['admission_window_ms'] = args.ember_admission_window_ms
    if ParallelConfig(**tp).compatibility() != contract:
        raise ValueError('Reconstructed ParallelConfig differs from qualified archive contract')
    write(out/'ember-tp.json', tp)
    suite = read(ROOT/'benchmarks/configs/core.json')
    suite['gpus'] = args.gpus
    suite['scenarios'] = [s for s in suite['scenarios'] if s['name']==args.scenario]
    write(out/'suite.json', suite)
    prepare(out/'suite.json', Path(cfg['historical_fixture']), out/'prepared')
    head = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    write(out/'identity-before.json', legacy.identity(cfg))
    reference_rows = read(source/f'runs/p0-{args.scenario}-ember/summary.json')['measurement']['requests']
    fixture_case = next(c for c in read(Path(cfg['historical_fixture']))['cases'] if c['name']==args.scenario)
    references = {p['text']: r['tokens'] for p,r in zip(fixture_case['prompts'], reference_rows)}
    if len(references)!=suite['scenarios'][0]['requests']:
        raise ValueError('Reference prompts do not match selected request count')
    output_tokens = fixture_case['output_tokens']
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg['model'], local_files_only=True)
    results, runs = [], []
    try:
        for arm in args.arms:
            verify_lease(args.allocation_id, args.gpus)
            if legacy.gpu_processes(args.gpus): raise RuntimeError('GPUs not clear before next arm')
            directory=out/arm;directory.mkdir()
            port=int(suite['targets'][arm]['url'].rsplit(':',1)[1])
            if arm=='ember':
                env=legacy.environment(cfg,'ember')
                cmd=[cfg['ember_python'],'-m','benchmarks.ember_server','--config',str(out/'ember-tp.json'),
                     '--model-name',suite['model'],'--port',str(port),'--ignore-eos',
                     '--allocation-id',args.allocation_id,'--evidence-dir',str(directory/'load-evidence')]
                cmd += ['--gpus', *map(str, args.gpus)]
                if args.ember_profile:
                    cmd.append('--profile')
                revision=head
            elif upstream:
                spec = upstream[arm]
                env = native_environment()
                cmd = [spec['python'], *[arg.format(model=cfg['model'], model_name=suite['model'], port=port)
                                        for arg in spec['args']]]
                revision = spec['version']
            elif arm=='sglang':
                env=legacy.environment(cfg,'sglang_plain')
                cmd=legacy.command(dict(cfg,port=port),'sglang_plain','native',directory)
                for flag in ('--disable-custom-all-reduce','--enable-torch-symm-mem','--enforce-disable-flashinfer-allreduce-fusion'):
                    cmd.remove(flag)
                cmd[cmd.index('--chunked-prefill-size')+1]=str(cfg['native_chunk_size'])
                cmd+=cfg['native_extra_args']+['--served-model-name',suite['model']]
                revision=read(source/'identity-before.json')['sglang']['sha256']
            else:
                env=native_environment()
                cmd=[args.vllm_python,'-m','vllm.entrypoints.openai.api_server','--model',cfg['model'],
                     '--served-model-name',suite['model'],'--tensor-parallel-size','4','--dtype','bfloat16',
                     '--max-model-len','4096','--max-num-seqs','64','--max-num-batched-tokens','2048',
                     '--gpu-memory-utilization','0.4','--host','127.0.0.1','--port',str(port),'--seed','0']
                revision=subprocess.check_output([args.vllm_python,'-c','import importlib.metadata as m; print(m.version("vllm"))'],text=True).strip()
            env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, args.gpus))
            manifest={'framework':arm,'revision':revision,'model':suite['model'],'gpus':args.gpus,
                      'args':cmd,'fresh_process':True,'dedicated':True,'purpose':purpose,
                      'mode':'load' if arm=='ember' else 'native'}
            version_code = '''import importlib.metadata as m, json
versions={}
for package in ('torch','transformers','flashinfer-python','sglang','vllm'):
 try:versions[package]=m.version(package)
 except m.PackageNotFoundError:pass
print(json.dumps(versions))'''
            manifest['packages']=json.loads(subprocess.check_output([cmd[0],'-c',version_code],text=True))
            write(directory/'server.json',manifest)
            write(directory/'command.json',{'argv':cmd,'env':{k:env[k] for k in env if k in ('CUDA_VISIBLE_DEVICES','PYTHONPATH','LD_LIBRARY_PATH','EMBER_BLAS_WORKSPACE_LIBRARY')}})
            proc=None;known=set();result={'arm':arm,'passed':False};memory=None
            try:
                if args.sample_memory:
                    memory=MemorySampler(args.gpus)
                    before_memory=memory.sample()
                with (directory/'server.log').open('w') as log:
                    proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    write(directory/'process.json',{'pid':proc.pid})
                    legacy.wait_ready(proc,suite['targets'][arm]['url'],'ember' if arm=='ember' else 'sglang_plain')
                    if memory is not None:
                        ready_memory=memory.sample()
                        memory.start()
                    if arm=='ember':
                        startup=read(directory/'load-evidence/startup.json')
                        result['zero_capture']=all(r['capture_calls']==r['cuda_capture_calls']==0 for r in startup['execution']['rank_startup'])
                        if not result['zero_capture']:raise AssertionError('LOAD captured graphs')
                    planned=plan(out/'prepared',arm,args.scenario,directory/'client',args.aiperf)
                    execute(planned,directory/'client',allocation_id=args.allocation_id,server_manifest=directory/'server.json')
                    raw=[json.loads(line) for line in (directory/'client/measure/profile_export_raw.jsonl').read_text().splitlines()]
                    if memory is not None:
                        last=max(r['responses'][-1]['perf_ns'] for r in raw)
                        time.sleep(max(0,(last+3_100_000_000-time.perf_counter_ns())/1e9))
                        if memory.errors:raise RuntimeError(memory.errors)
                        write(directory/'memory.json',summarize_memory(list(memory.rows),raw,before_memory,ready_memory))
                    checks=check_outputs(raw,references,tokenizer,output_tokens)
                    result.update(passed=True,requests=len(checks),
                                  text_matches_reference=all(c['text_matches_reference'] for c in checks),
                                  retokenized_ids_match_reference=all(c['retokenized_ids_match_reference'] for c in checks))
                    write(directory/'output-check.json',{'summary':result,'requests':checks})
                    runs.append(directory/'client')
            except Exception:
                result['error']=traceback.format_exc()
            finally:
                try:
                    if memory is not None:memory.stop(directory/'memory-samples.jsonl')
                finally:
                    if proc is not None:legacy.stop_server(proc,args.gpus,known)
                write(directory/'result.json',result)
            results.append(result);print(json.dumps(result),flush=True)
        if runs:summarize(runs,out/'report')
    finally:
        write(out/'identity-after.json',legacy.identity(cfg))
        write(out/'cleanup.json',{'gpu_processes':legacy.gpu_processes(args.gpus),'created_claims':[],
                                'released_claims':[],'reservation_retained':args.allocation_id})
        write(out/'results.json',results)
    if not all(r['passed'] for r in results) or len(results)!=len(args.arms):
        raise SystemExit(1)


if __name__=='__main__':main()
