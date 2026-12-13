"""One C64 LOAD per mode: cumulative baseline vs prefill GEMM/TP pipeline."""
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
    expected = ['ember/cli.py','ember/distributed/collective.py','ember/distributed/config.py','ember/distributed/worker.py']
    assert changed==expected, changed
    binaries = {str(p):sha(p) for p in sorted(runtime.rglob('*.so'))}
    blas = Path(env['EMBER_BLAS_WORKSPACE_LIBRARY']); binaries[str(blas)]=sha(blas)
    write('identity.json', {'versions':versions,'changed':changed,'binaries':binaries,
          'env':{k:env[k] for k in sorted(set(old['env'])|set(overrides))},'git_base':'70450d2'})
    tests = ['test_tp_row_pipeline','test_decode_relay','test_worker_pipeline','test_tp_engine','test_tp_contract',
             'test_scheduler','test_prefix_cache','test_memory_budget','test_kv_residency',
             'test_chunk_prefill','test_batched_prefill','test_step_resources','test_prefill_borrow',
             'test_decode_fastpath','test_greedy_output']
    cpu_env = dict(env,CUDA_VISIBLE_DEVICES='',PYTHONPATH=f'{root}/candidate:{runtime}')
    with (root/'cpu-tests.log').open('w') as log:
        result=subprocess.run([sys.executable,'-m','unittest',*('tests.'+t for t in tests)],
            cwd=root/'candidate',env=cpu_env,stdout=log,stderr=subprocess.STDOUT)
    assert result.returncode==0, 'CPU validation failed'
    print('CPU validation passed',flush=True)
    if '--cpu-only' in sys.argv:return
    def allocation():
        state=json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
        now=datetime.fromisoformat(state['now'])
        lease=next(a for a in state['my_allocations'] if a['kind']=='reservation' and a['state']=='active'
                   and set(a['active_gpu_ids'])>={'4','5','6','7'}
                   and datetime.fromisoformat(a['start'])<=now<datetime.fromisoformat(a['end']))
        assert state['monitor']['fresh'] and not state['monitor']['error']
        busy=subprocess.check_output(['nvidia-smi','-i','4,5,6,7','--query-compute-apps=pid',
                                      '--format=csv,noheader,nounits'],text=True).strip()
        assert not busy,busy
        return state,lease
    groups,commands=[],[]
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        state,lease=allocation();write('scheduler-before.json',state);write('allocation.json',lease)
        if '--probe' in sys.argv:
            probe_env=dict(env,PYTHONPATH=f'{root}/candidate:{runtime}')
            with (root/'probe.log').open('w') as log:
                p=subprocess.Popen([sys.executable,str(root/'candidate/experiments/probe_tp_row_pipeline.py'),str(root/'probe')],
                    cwd=root/'candidate',env=probe_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                groups.append(p.pid);p.wait(timeout=180)
            assert p.returncode==0, 'GPU row probe failed'
            print('GPU row probe passed',flush=True)
            return
        fixture=runs/'graph-memory-20261206/candidate/candidate/ember-load/summary.json'
        for name,mode,enabled in [('save','save',True),('baseline-load','load',False),
                                  ('candidate-load','load',True)]:
            source = 'candidate'
            allocation()
            run_env=dict(env,PYTHONPATH=f'{root/source}:{runtime}')
            args=[sys.executable,str(root/'candidate/experiments/compare_c64_stock_load.py'),
                  '--engine','ember','--mode',mode,'--out',str(root/name),
                  '--archive',str(root/'archive' if enabled else runs/'decode-relay-v2-20261207/archive'),
                  '--fixture',str(fixture)]
            if enabled: args.append('--prefill-tp-pipeline')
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
        for a,b in zip(baseline['rank_benchmark'],candidate['rank_benchmark']):
            assert a['prefill_tokens']==b['prefill_tokens']
            assert b['decode_async_submissions']>0 and b['device_token_copies']>0
            assert a['pipelined_row_calls']==0 and b['pipelined_row_calls']>0
            assert b['command_completion_fences']==b['prefill_async_submissions']+b['decode_async_submissions']
        metrics=('tokens_per_second','generation_seconds','after_memory_mib','execution','decode_batch_counts')
        result={name:{k:r[k] for k in metrics} for name,r in [('baseline',baseline),('candidate',candidate)]}
        result['throughput_change_pct']=100*(candidate['tokens_per_second']/baseline['tokens_per_second']-1)
        result['startup_seconds']={r['name']:r['startup_seconds'] for r in commands}
        result['passed']=True;write('comparison.json',result);print(json.dumps(result),flush=True)
        assert binaries=={p:sha(Path(p)) for p in binaries}
    finally:
        for group in groups:
            try:os.killpg(group,signal.SIGKILL)
            except ProcessLookupError:pass
        write('cleanup.json',{'groups':groups,'claims_created':[],'reserves_cancelled':[],
            'gpu_processes':subprocess.check_output(['nvidia-smi','-i','4,5,6,7',
                '--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()})
        write('scheduler-final.json',json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7'])))


if __name__=='__main__':main()
