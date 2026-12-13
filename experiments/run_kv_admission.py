"""One C64 LOAD per mode: admission-time KV preparation on the qualified first-token relay baseline."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    root = Path(sys.argv[1]).resolve()
    runs = root.parent
    old = json.loads((runs/'current-stock-c64-mean-20261207/job.json').read_text())
    env = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_'))
           and k not in ('PYTHONPATH','LD_PRELOAD')}
    env.update(old['env'])
    overrides = next(c['env'] for c in old['commands'] if c['name']=='round-01-ember')
    env.update(overrides)
    runtime = runs/'restore-native-pipeline-20261204/runtime-v4'
    def write(name, value):
        (root/name).write_text(json.dumps(value,indent=2))
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    versions = {name:{p.relative_to(root/name).as_posix():sha(p)
                for p in sorted((root/name/'ember').rglob('*.py'))} for name in ('baseline','candidate')}
    changed = [p for p,h in versions['candidate'].items() if versions['baseline'].get(p)!=h]
    expected = ['ember/cli.py', 'ember/scheduling/scheduler.py', 'ember/distributed/config.py', 'ember/distributed/engine.py', 'ember/distributed/worker.py']
    assert changed==expected, changed
    binaries = {str(p):sha(p) for p in sorted(runtime.rglob('*.so'))}
    blas = Path(env['EMBER_BLAS_WORKSPACE_LIBRARY']); binaries[str(blas)]=sha(blas)
    write('identity.json', {'versions':versions,'changed':changed,'binaries':binaries,
          'env':{k:env[k] for k in sorted(set(old['env'])|set(overrides))},'git_base':'70450d2'})
    tests = ['test_kv_admission_reservation','test_prefill_coalescing','test_dynamic_scheduling','test_generation_stops','test_prefill_kv_only','test_prefill_prepare','test_operator_resources','test_llama','test_prefill_graphs','test_graph_restore','test_graph_timing','test_resource_integration','test_worker_preparation','test_weight_pipeline','test_prefill_overlap','test_decode_relay','test_worker_pipeline','test_tp_engine','test_tp_contract',
             'test_scheduler','test_prefix_cache','test_memory_budget','test_kv_residency',
             'test_chunk_prefill','test_batched_prefill','test_step_resources','test_prefill_borrow',
             'test_decode_fastpath','test_greedy_output']
    cpu_env = dict(env,CUDA_VISIBLE_DEVICES='',PYTHONPATH=f'{root}/candidate:{runtime}')
    if '--load-only' not in sys.argv:
        with (root/'cpu-tests.log').open('w') as log:
            result=subprocess.run([sys.executable,'-m','unittest',*('tests.'+t for t in tests)],
                cwd=root/'candidate',env=cpu_env,stdout=log,stderr=subprocess.STDOUT)
        assert result.returncode==0, 'CPU validation failed'
        print('CPU validation passed',flush=True)
    if '--cpu-only' in sys.argv:return
    groups,commands,claims=[],[],[]
    def allocation():
        state=json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
        assert state['monitor']['fresh'] and not state['monitor']['error']
        busy=subprocess.check_output(['nvidia-smi','-i','4,5,6,7','--query-compute-apps=pid',
                                      '--format=csv,noheader,nounits'],text=True).strip()
        assert not busy,busy
        now=datetime.fromisoformat(state['now'])
        lease=next((a for a in state['my_allocations'] if a['state']=='active'
                   and set(a['active_gpu_ids'])>={'4','5','6','7'}
                   and datetime.fromisoformat(a['start'])<=now<datetime.fromisoformat(a['end'])),None)
        if lease is None:
            result=json.loads(subprocess.check_output(['scheduler','claim','acquire','--gpus','4','5','6','7']))
            write('claim-acquire.json',result)
            previous={a['id'] for a in state['my_allocations']}
            state=json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
            lease=next(a for a in state['my_allocations'] if a['kind']=='claim' and a['state']=='active'
                       and set(a['active_gpu_ids'])>={'4','5','6','7'})
            if lease['id'] not in previous:claims.append(lease['id'])
        return state,lease
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        state,lease=allocation();write('scheduler-before.json',state);write('allocation.json',lease)
        fixture=runs/'graph-memory-20261206/candidate/candidate/ember-load/summary.json'
        for name,mode,enabled in [('baseline-load','load',False),
                                  ('candidate-load','load',True)]:
            if mode=='save' and '--reuse-save' in sys.argv:
                assert (root/'archive/complete.json').is_file()
                continue
            source = 'candidate'
            allocation()
            run_env=dict(env,PYTHONPATH=f'{root}/diagnostic:{root/source}:{runtime}')
            args=[sys.executable,str(root/'candidate/experiments/compare_c64_stock_load.py'),
                  '--engine','ember','--mode',mode,'--out',str(root/name),
                  '--archive',str(runs/'prefill-coalescing-20261207/archive'),
                  '--fixture',str(fixture)]
            args.append('--prefill-decode-overlap')
            args.append('--overlap-weight-loading')
            args.append('--worker-prepare-overlap')
            args.append('--prefill-graphs')
            args.append('--prefill-tail-graphs')
            args.append('--prefill-qkv-fusion')
            args.append('--prefill-kv-only')
            args.append('--request-timing')
            args.append('--coalesce-prefill')
            args.append('--prefill-token-relay')
            if enabled:args.append('--reserve-request-kv')
            if mode=='load':args.append('--verify-relay')
            with (root/(name+'.log')).open('w') as log:
                start=time.monotonic()
                p=subprocess.Popen(args,cwd=root/source,env=run_env,stdout=log,
                                   stderr=subprocess.STDOUT,start_new_session=True)
                groups.append(p.pid);p.wait(timeout=420)
            row={'name':name,'source':source,'pipeline':enabled,'args':args,'exit_code':p.returncode,
                 'start_monotonic':start,'wall_seconds':time.monotonic()-start}
            ready=root/name/'ready.json'
            if ready.exists():row['startup_seconds']=json.loads(ready.read_text())['ready_monotonic']-start
            commands.append(row);write('commands.json',commands);print(json.dumps(row),flush=True)
            assert p.returncode==0,f'{name} failed'
        baseline=json.loads((root/'baseline-load/summary.json').read_text())
        candidate=json.loads((root/'candidate-load/summary.json').read_text())
        assert baseline['tokens']==candidate['tokens'] and baseline['input_ids']==candidate['input_ids']
        assert baseline['relay_checks']==candidate['relay_checks']
        for summary in (baseline,candidate):
            assert sum(int(k)*v for k,v in summary['decode_batch_counts'].items())==1984
            assert summary['execution']['prefix_hit_tokens']==summary['execution']['kv_preemptions']==0
        for a,b in zip(baseline['rank_benchmark'],candidate['rank_benchmark']):
            assert a['prefill_tokens']==b['prefill_tokens']
            assert a['worker_preparation']['pending_commands']>0
            assert a['prefill_graphs']['graphs']==18
            assert b['prefill_graphs']['graphs']==18
            assert b['prefill_graphs']['by_shape']['512x4']>0
            assert a['prefill_sample_submissions']>0 and b['prefill_sample_submissions']>0
            assert b['kv_updates']['calls']<a['kv_updates']['calls']
            assert b['worker_preparation']['pending_commands']>0
            assert b['worker_preparation']['sampled_gpu_busy']>0
            assert b['decode_async_submissions']>0 and b['device_token_copies']>0
            assert a['overlapped_iterations']>0 and b['overlapped_iterations']>0
            assert b['command_completion_fences']==b['prefill_async_submissions']+b['decode_async_submissions']-b['joined_async_submissions']
        assert candidate['kv_admission']['kv_admission_reservations']==64
        metrics=('kv_admission','request_metrics','tokens_per_second','generation_seconds','after_memory_mib','execution','decode_batch_counts','rank_benchmark')
        result={name:{k:r[k] for k in metrics} for name,r in [('baseline',baseline),('candidate',candidate)]}
        result['throughput_change_pct']=100*(candidate['tokens_per_second']/baseline['tokens_per_second']-1)
        result['startup_seconds']={r['name']:r['startup_seconds'] for r in commands}
        import math,statistics
        def latency(summary):
            requests=summary['request_metrics']
            def distribution(values):
                values=sorted(values)
                return {'count':len(values),'mean_ms':statistics.mean(values)*1000,
                        **{name:values[min(len(values)-1,math.ceil(q*len(values))-1)]*1000
                           for name,q in [('p50_ms',.5),('p95_ms',.95),('p99_ms',.99),('max_ms',1)]}}
            return {'token_intervals':distribution([t for r in requests for t in r['token_intervals_seconds']]),
                    'request_mean_tpot':distribution([statistics.mean(r['token_intervals_seconds']) for r in requests]),
                    'ttft':distribution([r['ttft_seconds'] for r in requests])}
        result['latency']={'baseline':latency(baseline),'candidate':latency(candidate)}
        result['passed']=True;write('comparison.json',result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('baseline','candidate')}),flush=True)
        assert binaries=={p:sha(Path(p)) for p in binaries}
    finally:
        for group in groups:
            try:os.killpg(group,signal.SIGKILL)
            except ProcessLookupError:pass
        for claim in claims:
            subprocess.run(['scheduler','claim','release',claim],check=True,stdout=subprocess.DEVNULL)
        write('cleanup.json',{'groups':groups,'claims_created':claims,'claims_released':claims,'reserves_cancelled':[],
            'gpu_processes':subprocess.check_output(['nvidia-smi','-i','4,5,6,7',
                '--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()})
        write('scheduler-final.json',json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7'])))


if __name__=='__main__':main()
