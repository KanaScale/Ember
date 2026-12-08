"""Fresh native SGLang reference for the decode preparation LOAD experiment."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time


def main():
    root = Path(sys.argv[1]).resolve()
    old = root.parent.parent/'three-way-metrics-20261208e'
    sys.path.insert(0,str(old/'source'))
    from experiments import three_way_metrics as m
    cfg = json.loads((old/'config.json').read_text())
    cfg.pop('borrowed_gpu_permission',None)
    cfg['port'] = 31982
    fixture = json.loads((old/'results/fixture.json').read_text())
    mode = 'baseline'
    m.write(root/'config.json',cfg)
    process = None
    try:
        for case in [c for c in fixture['cases'] if c['name'] in ('short_decode','shared_prefix_c16_warm')]:
            directory = root/(case['name']+'-'+mode)
            if (directory/'summary.json').exists():
                assert json.loads((directory/'summary.json').read_text())['passed']
                continue
            deadline=time.monotonic()+20
            while True:
                allocation=json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
                if allocation['monitor']['fresh'] and not allocation['monitor']['error'] and not any(allocation['monitor']['processes'].values()):break
                assert time.monotonic()<deadline
                time.sleep(2)
            now = datetime.fromisoformat(allocation['now'])
            assert allocation['monitor']['fresh'] and not allocation['monitor']['error']
            assert not any(allocation['monitor']['processes'].values())
            lease = next(a for a in allocation['my_allocations'] if a['state']=='active' and set(a['active_gpu_ids']) >= {'4','5','6','7'} and datetime.fromisoformat(a['start']) <= now < datetime.fromisoformat(a['end']))
            assert (datetime.fromisoformat(lease['end'])-now).total_seconds()>180
            directory.mkdir()
            m.write(directory/'allocation.json',allocation)
            env = m.environment(cfg,'sglang_plain')
            command = m.command(cfg,'sglang_plain','load',directory)
            m.write(directory/'command.json',dict(command=command,env={k:v for k,v in env.items() if k.startswith(('SG','CUDA','PYTHONPATH','LD_','OMP','NVIDIA'))}))
            url='http://127.0.0.1:'+str(cfg['port'])
            with (directory/'server.log').open('w') as log:
                start=time.perf_counter()
                process=subprocess.Popen(command,env=env,cwd=cfg['sglang_source'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                m.wait_ready(process,url,'sglang_plain')
                startup=time.perf_counter()-start
                m.request(url,'sglang_plain','Continue the alphabet after A, B, C:',8,threading.Barrier(1))
                warmup=m.wave(url,'sglang_plain',case,cfg['gpus']) if case['cache']=='warm' else None
                (directory/'armed').touch()
                measurement=m.wave(url,'sglang_plain',case,cfg['gpus'])
                (directory/'stop').touch()
                expected=json.loads((old/'results/runs'/('round-01-'+case['name']+'-sglang_plain')/'summary.json').read_text())
                m.write(directory/'measurement.json',measurement)
                assert [q['tokens'] for q in measurement['requests']]==[q['tokens'] for q in expected['measurement']['requests']]
                m.write(directory/'summary.json',dict(case=case['name'],mode=mode,startup_seconds=startup,measurement=measurement,warmup=warmup,passed=True))
                print(json.dumps(dict(case=case['name'],mode=mode,throughput=measurement['output_tokens_per_second'],passed=True)),flush=True)
            m.stop_server(process,cfg['gpus']);process=None
        m.write(root/(mode+'-completed.json'),dict(passed=True))
    finally:
        if process is not None:m.stop_server(process,cfg['gpus'])
        m.write(root/'cleanup.json',dict(gpu_processes=m.gpu_processes(cfg['gpus']),claims_created=[],reserves_cancelled=[]))


if __name__=='__main__':main()
