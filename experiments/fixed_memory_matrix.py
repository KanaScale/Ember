"""Budget x client concurrency comparison, using the canonical worktree and AIPerf."""
import argparse
import datetime
from dataclasses import fields
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from benchmarks.core import ROOT, read, write, prepare, plan, digest
from benchmarks.runner import verify_lease, execute
from benchmarks.memory import MemorySampler, summarize_memory
from benchmarks.report import normalize
from benchmarks.stream_audit import audit_stream
from benchmarks.upstream import native_environment, verify_latest
from ember.distributed.config import ParallelConfig
from experiments.kv_capacity_probe import source_identity

GPUS = [0, 1, 2, 3]
GIB = 2**30
AIPERF = '/data/nvme2/kanascale/envs/ember-benchmark/bin/aiperf'


def calibrated_peak(directory, arm, measured_gib):
    if arm != 'ember':
        return measured_gib
    execution = read(directory/'load-evidence/final.json')['execution']
    capacity = execution['memory_budget']['kv_budget_bytes']
    # Elastic KV may not be filled by the short calibration workload. Reserve
    # its remaining capacity rather than misclassifying it as free overhead.
    unused = max(max(0, capacity-r['kv_residency']['peak_resident_bytes'])
                 for r in execution['rank_final'])
    return measured_gib + unused/GIB


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allocation-id')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--stress-c128', action='store_true')
    parser.add_argument('--reuse-calibration', type=Path)
    args = parser.parse_args()
    if ROOT != Path('/home/kanascale/Ember').resolve():
        parser.error('Use the canonical h20 worktree')
    sys.path.insert(0, str(ROOT/'experiments'))
    import three_way_metrics as legacy
    from transformers import AutoTokenizer
    out = args.output.resolve()
    cfg = read(ROOT/'experiments/runs/comparison-v2-20261208/config.json')
    cfg['gpus'] = GPUS
    archive = ROOT/'experiments/runs/decode-reduce-norm-c16-20261208/archive'
    upstream = read(ROOT/'benchmarks/configs/baselines.json')
    suite = read(ROOT/'benchmarks/configs/core.json')
    suite.update(gpus=GPUS, slo_ms={}, scenarios=[dict(name=f'long_c{c}', case='long_prefill_c64',
        load='concurrency', concurrency=c, requests=128, output_tokens=1024, cache='cold') for c in (32,64)])
    if args.stress_c128:
        if args.prepare_only or not args.reuse_calibration:
            parser.error('Stress uses the already prepared dataset and --reuse-calibration')
        suite['scenarios']=[dict(name='long_c128',case='long_context_c4',load='concurrency',
            concurrency=128,requests=256,output_tokens=1024,cache='cold')]
    cal = dict(suite, scenarios=[dict(name='calibration', case='long_prefill_c64',load='concurrency',
        concurrency=64,requests=64,output_tokens=32,cache='cold')])
    tokenizer = AutoTokenizer.from_pretrained(cfg['model'], local_files_only=True)
    if args.prepare_only:
        out.mkdir(parents=True, exist_ok=False)
        write(out/'suite.json', suite)
        write(out/'calibration-suite.json', cal)
        prepare(out/'suite.json', Path(cfg['historical_fixture']), out/'prepared', tokenizer=tokenizer)
        prepare(out/'calibration-suite.json', Path(cfg['historical_fixture']), out/'calibration-prepared')
        datasets = [out/'prepared'/f'long_c{c}.jsonl' for c in (32,64)]
        assert digest(datasets[0]) == digest(datasets[1])
        prompts = [json.loads(s)['texts'][0] for s in datasets[0].read_text().splitlines()]
        assert len(prompts) == len(set(prompts)) == 128
        assert all(len(tokenizer.encode(s,add_special_tokens=True))==2048 for s in prompts)
        for c in (32,64):
            for arm in ('ember','vllm','sglang'):
                planned = plan(out/'prepared',arm,f'long_c{c}',out/'dry-plan'/f'{arm}-c{c}',AIPERF)
                assert planned['expected_requests'] == 128
        write(out/'upstream-versions.json',verify_latest(upstream,['vllm','sglang']))
        write(out/'design.json',dict(budgets_gib=[24,28,32],concurrency=[32,64],requests=128,
            input_tokens=2048,output_tokens=1024,gpus=GPUS,formal_units=18,
            calibration='one 64-request/32-output run per framework and budget',
            sglang='native prefill graph selection; prefill graph row cap 2048'))
        print('Prepared 128 distinct prompts, two identical datasets, six client plans and version verification.',flush=True)
        return
    if not args.allocation_id:
        parser.error('--allocation-id is required for execution')
    assert read(out/'suite.json') == suite
    write(out/'upstream-versions-run.json', verify_latest(upstream,['vllm','sglang']))
    contract = read(archive/'complete.json')['identity']['configuration']
    tp = {k:v for k,v in contract.items() if k in {f.name for f in fields(ParallelConfig)}}
    tp.update(model=cfg['model'],mode='load',archive=str(archive),prefill_token_relay=True,
              admission_window_ms=4,mixed_forward=True,batch_token_budget=2048)
    assert ParallelConfig(**tp).compatibility() == contract
    def identity():
        value=source_identity(cfg,archive,legacy)
        value['source']['experiments/fixed_memory_matrix.py']=digest(Path(__file__))
        return value
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGALRM,stop)
    memory=MemorySampler(GPUS)
    total=min(v['total_bytes'] for v in memory.sample()['devices'].values())
    memory.stop(out/'device-initial-samples.jsonl')
    original=read(ROOT/'experiments/runs/fixed-memory-c64-20261209/formal-parameters.json')
    original_id=identity()
    write(out/'identity-before.json', original_id)
    (out/'git-before.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
    (out/'source.patch').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    version_code="import importlib.metadata as m,json; print(json.dumps({p:m.version(p) for p in ('torch','transformers','flashinfer-python')}))"
    write(out/'dependencies.json',{arm:json.loads(subprocess.check_output([exe,'-c',version_code],text=True))
        for arm,exe in [('ember',cfg['ember_python']),('vllm',upstream['vllm']['python']),('sglang',upstream['sglang']['python'])]})
    results=[]
    parameters={}
    expected_prompts={json.loads(s)['texts'][0] for s in
        (out/'prepared'/f"{suite['scenarios'][0]['name']}.jsonl").read_text().splitlines()}
    reference_path=out/'reference-outputs.json'
    reference=read(reference_path) if reference_path.exists() else None

    def unit(arm,budget,scenario,parameter,directory):
        nonlocal reference
        state=verify_lease(args.allocation_id,GPUS)
        lease=next(x for x in state['my_allocations'] if x['id']==args.allocation_id)
        remaining=(datetime.datetime.fromisoformat(lease['end'])-datetime.datetime.fromisoformat(state['now'])).total_seconds()
        minimum_remaining=900 if args.stress_c128 else 600
        if remaining<minimum_remaining:
            raise RuntimeError(f'Less than {minimum_remaining} seconds remain in allocation; stop between units')
        signal.alarm(int(min(900,remaining-60)))
        if legacy.gpu_processes(GPUS):raise RuntimeError('Serving GPUs have existing processes')
        directory.mkdir(parents=True,exist_ok=False)
        before_id=identity(); assert before_id==original_id
        write(directory/'identity-before.json',before_id)
        write(directory/'allocation.json',state)
        url=suite['targets'][arm]['url'];port=url.rsplit(':',1)[1]
        if arm=='ember':
            tp['load_device_memory_budget_mib']=int(parameter)
            assert ParallelConfig(**tp).compatibility()==contract
            write(directory/'tp-config.json',tp)
            env=legacy.environment(cfg,'ember')
            cmd=[cfg['ember_python'],'-m','benchmarks.ember_server','--config',str(directory/'tp-config.json'),
                 '--model-name',suite['model'],'--port',port,'--ignore-eos','--allocation-id',args.allocation_id,
                 '--evidence-dir',str(directory/'load-evidence'),'--gpus',*map(str,GPUS)]
            revision=before_id['commit']
        else:
            spec=upstream[arm];env=native_environment()
            cmd=[spec['python'],*[x.format(model=cfg['model'],model_name=suite['model'],port=port) for x in spec['args']]]
            flag='--gpu-memory-utilization' if arm=='vllm' else '--mem-fraction-static'
            cmd[cmd.index(flag)+1]=str(parameter)
            if arm=='sglang':
                i=cmd.index('--cuda-graph-backend-prefill');del cmd[i:i+2]
                cmd += ['--cuda-graph-max-bs-prefill','2048']
            revision=spec['version']
        env['CUDA_VISIBLE_DEVICES']='0,1,2,3'
        write(directory/'server.json',dict(framework=arm,revision=revision,model=suite['model'],gpus=GPUS,args=cmd,
            fresh_process=True,dedicated=True,purpose='fixed-memory-matrix',mode='load' if arm=='ember' else 'native'))
        write(directory/'command.json',dict(argv=cmd,env={k:env.get(k) for k in
            ('CUDA_VISIBLE_DEVICES','PYTHONPATH','LD_LIBRARY_PATH','EMBER_BLAS_WORKSPACE_LIBRARY')}))
        m=MemorySampler(GPUS);before=m.sample();m.start();proc=None;ready=None
        result=dict(arm=arm,budget_gib=budget,scenario=scenario,parameter=parameter,passed=False)
        print('START',str(directory.relative_to(out)),parameter,flush=True)
        try:
            with (directory/'server.log').open('w') as log:
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                write(directory/'process.json',dict(pid=proc.pid))
                legacy.wait_ready(proc,url,'ember' if arm=='ember' else 'sglang_plain',timeout=480)
                ready=m.sample();write(directory/'ready-memory.json',ready)
                if arm=='ember':
                    startup=read(directory/'load-evidence/startup.json')
                    assert all(r['capture_calls']==r['cuda_capture_calls']==0 for r in startup['execution']['rank_startup'])
                prepared=out/('calibration-prepared' if scenario=='calibration' else 'prepared')
                planned=plan(prepared,arm,scenario,directory/'client',AIPERF)
                if args.stress_c128:
                    for stage in planned['stages']:
                        cmdline=stage['command']
                        cmdline[cmdline.index('--request-timeout-seconds')+1]='300'
                execute(planned,directory/'client',allocation_id=args.allocation_id,server_manifest=directory/'server.json')
                raw=[json.loads(s) for s in (directory/'client/measure/profile_export_raw.jsonl').read_text().splitlines()]
                last=max(r['responses'][-1]['perf_ns'] for r in raw)
                time.sleep(max(0,(last+3_300_000_000-time.perf_counter_ns())/1e9))
                assert not m.errors,m.errors
                mem=summarize_memory(list(m.rows),raw,before,ready);write(directory/'memory.json',mem)
                service=[r for r in m.rows if r['perf_ns']>=ready['perf_ns']]
                peak=max(v['used_bytes'] for r in service for v in r['devices'].values())
                result.update(service_peak_gib=peak/GIB,within_budget=peak<=budget*GIB)
                outputs={};errors=[]
                for r in raw:
                    audit=audit_stream(r,planned['dataset']['output_tokens'])
                    errors.extend(audit['errors'])
                    prompt=r['payload']['prompt'];assert prompt not in outputs
                    outputs[prompt]=audit['text']
                assert len(outputs)==planned['expected_requests'] and not errors,errors
                write(directory/'outputs.json',outputs)
                if scenario!='calibration':
                    assert set(outputs)==expected_prompts
                    retokenized=[len(tokenizer.encode(s,add_special_tokens=False)) for s in outputs.values()]
                    assert set(retokenized)=={1024}
                    if reference is None:
                        reference=outputs;write(reference_path,reference)
                    mismatches=[p for p in outputs if outputs[p]!=reference[p]]
                    result['output_mismatches']=len(mismatches)
                    write(directory/'output-check.json',dict(requests=len(outputs),lengths=sorted(set(retokenized)),
                        mismatch_prompts=mismatches))
                n=normalize(directory/'client/measure/profile_export_aiperf.json',planned)
                assert n['validated']
                result.update(passed=True,throughput=n['usage_output_tokens_per_second'],metrics=n['metrics'],interval_seconds=n['interval_seconds'])
        except Exception:
            result['error']=traceback.format_exc()
            print('UNIT ERROR',result['error'],flush=True)
        finally:
            try:m.stop(directory/'memory-samples.jsonl')
            finally:
                if proc is not None:legacy.stop_server(proc,GPUS,set())
            if ready:
                startup_rows=[r for r in m.rows if r['perf_ns']<=ready['perf_ns']]
                result['startup_peak_gib']=max(v['used_bytes'] for r in startup_rows for v in r['devices'].values())/GIB
            after_id=identity();write(directory/'identity-after.json',after_id)
            assert before_id==after_id
            remaining=legacy.gpu_processes(GPUS)
            write(directory/'cleanup.json',dict(gpu_processes=remaining,reservation_retained=args.allocation_id))
            assert not remaining
            write(directory/'result.json',result)
            signal.alarm(0)
        print('DONE',str(directory.relative_to(out)),json.dumps({k:result.get(k) for k in
            ('passed','within_budget','throughput','service_peak_gib','output_mismatches')}),flush=True)
        return result

    try:
        for bi,budget in enumerate((24,28,32)):
            params={arm:original[arm]+((budget-24)*1024 if arm=='ember' else (budget-24)*GIB/total)
                    for arm in ('ember','vllm','sglang')}
            # SGLang now uses its normal prefill graph; account for it in the same total budget.
            for arm in (() if args.reuse_calibration else ('vllm','ember','sglang')):
                d=out/f'b{budget}'/'calibration'/arm
                res=read(d/'result.json') if (d/'result.json').exists() else unit(arm,budget,'calibration',params[arm],d)
                if not res['passed']:raise RuntimeError('Calibration failed: '+str(d))
                projected=calibrated_peak(d,arm,res['service_peak_gib'])
                delta=(budget-.25-projected)*GIB
                params[arm]+=math.floor(delta/2**20) if arm=='ember' else delta/total
                write(d/'calibration-adjustment.json',dict(projected_full_pool_peak_gib=projected,
                    target_gib=budget-.25,adjusted_parameter=params[arm]))
            if args.reuse_calibration:
                params=read(args.reuse_calibration)[str(budget)].copy()
            parameters[str(budget)]=params
            write(out/'parameters.json',parameters)
            for ci,concurrency in enumerate((128,) if args.stress_c128 else (32,64)):
                scenario=f'long_c{concurrency}'
                order=('vllm','ember','sglang')
                offset=(bi+ci)%3;order=order[offset:]+order[:offset]
                for arm in order:
                    d=out/f'b{budget}'/scenario/arm
                    res=read(d/'result.json') if (d/'result.json').exists() else unit(arm,budget,scenario,params[arm],d)
                    if not res['passed']:raise RuntimeError('Formal run failed: '+str(d))
                    if not res['within_budget']:
                        # A budget violation is invalid, never selected for its throughput.
                        delta=(budget-.25-res['service_peak_gib'])*GIB
                        adjusted=params[arm]+(math.floor(delta/2**20) if arm=='ember' else delta/total)
                        retry=d.with_name(arm+'-budget-retry')
                        res=read(retry/'result.json') if (retry/'result.json').exists() else unit(arm,budget,scenario,adjusted,retry)
                        res['retried_for_budget']=True
                    results.append(res)
                    write(out/'results.json',results)
                    if not res['passed'] or not res['within_budget']:raise RuntimeError('Budget retry did not qualify')
        write(out/'complete.json',dict(units=len(results),all_passed=all(x['passed'] and x['within_budget'] for x in results),
            all_outputs_equal=all(x.get('output_mismatches')==0 for x in results)))
    finally:
        write(out/'identity-after.json',identity())
        write(out/'cleanup.json',dict(gpu_processes=legacy.gpu_processes(GPUS),reservation_retained=args.allocation_id))


if __name__=='__main__':
    main()
