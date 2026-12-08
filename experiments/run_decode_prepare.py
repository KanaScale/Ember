"""Decode preparation fusion on the validated Tensor Core baseline."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.request import urlopen


def main():
    root=Path(sys.argv[1]).resolve();old=root.parent/'three-way-metrics-20261208e'
    sys.path.insert(0,str(old/'source'))
    from experiments import three_way_metrics as m
    original=json.loads((old/'config.json').read_text());original.pop('borrowed_gpu_permission',None)
    prior=root.parent/'tensor-core-decode-20261208'
    original.update(ember_source=str(prior/'candidate-split'),output=str(prior/'results-split'))
    fixture=json.loads((old/'results/fixture.json').read_text())
    cases=[c for c in fixture['cases'] if c['name'] in ('short_decode','shared_prefix_c16_warm')]
    process=None
    candidate='candidate-packet' if '--packet' in sys.argv else 'candidate'
    arms=([('load',candidate,[case]) for case in cases] if '--packet' in sys.argv else
          [('save',candidate,cases)] + [('load',version,[case]) for case in cases for version in ('baseline',candidate)])
    try:
        for mode,version,workloads in arms:
            name='save-'+version if mode=='save' else workloads[0]['name']+'-'+version
            directory=root/name
            if (directory/'summary.json').exists():
                assert json.loads((directory/'summary.json').read_text())['passed']
                continue
            cfg=dict(original,port=31983)
            if version!='baseline':cfg.update(ember_source=str(root/version),output=str(root/'results'))
            deadline=time.monotonic()+20
            while True:
                state=json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
                if state['monitor']['fresh'] and not state['monitor']['error'] and not any(state['monitor']['processes'].values()):break
                assert time.monotonic()<deadline,'GPU observation not empty/fresh'
                time.sleep(2)
            now=datetime.fromisoformat(state['now'])
            lease=next(a for a in state['my_allocations'] if a['state']=='active' and set(a['active_gpu_ids'])>={'4','5','6','7'} and datetime.fromisoformat(a['start'])<=now<datetime.fromisoformat(a['end']))
            assert (datetime.fromisoformat(lease['end'])-now).total_seconds()>180
            assert not m.gpu_processes(cfg['gpus'])
            directory.mkdir()
            m.write(directory/'allocation.json',state);m.write(directory/'config.json',cfg)
            env=m.environment(cfg,'ember');command=m.command(cfg,'ember',mode,directory)
            m.write(directory/'command.json',dict(command=command,env={k:v for k,v in env.items() if k.startswith(('EMBER','FOUNDRY','CUDA','PYTHONPATH','LD_'))}))
            url='http://127.0.0.1:'+str(cfg['port'])
            with (directory/'server.log').open('w') as log:
                start=time.perf_counter()
                process=subprocess.Popen(command,env=env,cwd=cfg['ember_source'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                m.wait_ready(process,url,'ember');startup=time.perf_counter()-start
                m.request(url,'ember','Continue the alphabet after A, B, C:',8,threading.Barrier(1))
                results=[]
                for case in workloads:
                    warmup=m.wave(url,'ember',case,cfg['gpus']) if case['cache']=='warm' else None
                    measurement=m.wave(url,'ember',case,cfg['gpus'])
                    expected=json.loads((old/'results/runs'/('round-01-'+case['name']+'-ember')/'summary.json').read_text())['measurement']
                    matches=[a['tokens']==b['tokens'] for a,b in zip(measurement['requests'],expected['requests'])]
                    row=dict(case=case['name'],measurement=measurement,warmup=warmup,output_matches=matches)
                    m.write(directory/(case['name']+'.json'),row);results.append(row)
                with urlopen(url+'/stats') as response:stats=json.load(response)
                passed=all(all(r['output_matches']) for r in results)
                if mode=='load':passed=passed and all(r['cuda_capture_calls']==r['capture_calls']==0 for r in stats['rank_startup'])
                summary=dict(mode=mode,version=version,startup_seconds=startup,results=results,stats=stats,passed=passed)
                m.write(directory/'summary.json',summary)
                print(json.dumps(dict(name=name,startup_seconds=startup,passed=passed,throughput=[r['measurement']['output_tokens_per_second'] for r in results])),flush=True)
                assert passed,'output or zero-capture validation failed; raw results retained'
            m.stop_server(process,cfg['gpus']);process=None
        m.write(root/('completed-packet.json' if '--packet' in sys.argv else 'completed.json'),dict(passed=True,arms=len(arms)))
    finally:
        if process is not None:m.stop_server(process,original['gpus'])
        m.write(root/'cleanup.json',dict(gpu_processes=m.gpu_processes(original['gpus']),claims_created=[],reserves_cancelled=[]))


if __name__=='__main__':main()
