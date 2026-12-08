"""Same two HTTP workloads: one uninstrumented LOAD and one traced LOAD each."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from urllib.request import urlopen


def main():
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root/'diagnostic-baseline'))
    from experiments import three_way_metrics as m
    old = root.parent/'three-way-metrics-20261208e'
    cfg = json.loads((old/'config.json').read_text())
    fixture = json.loads((old/'results/fixture.json').read_text())
    cfg.pop('borrowed_gpu_permission', None)
    cfg['port'] = 31987
    cfg['output'] = str(root.parent/'decode-prepare-20261208/results')
    allocation = json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
    now = datetime.fromisoformat(allocation['now'])
    assert allocation['monitor']['fresh'] and not allocation['monitor']['error']
    assert not any(allocation['monitor']['processes'].values())
    lease = next(a for a in allocation['my_allocations'] if a['state']=='active' and
                 set(a['active_gpu_ids']) >= {'4','5','6','7'} and
                 datetime.fromisoformat(a['start']) <= now < datetime.fromisoformat(a['end']))
    m.write(root/'allocation.json', lease)
    m.write(root/'scheduler-before.json', allocation)
    m.write(root/'config.json', cfg)
    rows = []
    process = None
    claim = sys.argv[2]
    try:
        for case in [c for c in fixture['cases'] if c['name'] in ('shared_prefix_c16_warm',)]:
            for mode in ('diagnostic-baseline','diagnostic-candidate'):
                suffix = mode
                directory = root/(case['name']+'-'+suffix)
                if (directory/'summary.json').exists():
                    row = json.loads((directory/'summary.json').read_text())
                    assert row['passed']
                    rows.append(row)
                    continue
                assert datetime.now().astimezone() < datetime.fromisoformat(lease['end'])
                assert not m.gpu_processes(cfg['gpus'])
                directory.mkdir()
                cfg['ember_source'] = str(root/mode)
                env = m.environment(cfg, 'ember')
                env['DECODE_TIMELINE_OUTPUT'] = str(directory)
                command = m.command(cfg, 'ember', 'load', directory)
                if '--nsys' in sys.argv:
                    env.update(DECODE_TIMELINE_NSYS='1',DECODE_NSYS_BATCH=str(len(case['prompts'])),
                               DECODE_NSYS_POSITION=str(len(case['prompts'][0]['input_ids'])+8))
                    command=['nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
                             '--cuda-graph-trace=node','--capture-range=cudaProfilerApi',
                             '--capture-range-end=stop','--output='+str(directory/'trace'),*command]
                m.write(directory/'command.json', {'command':command,'env':{k:env[k] for k in env if k.startswith(('EMBER_','FOUNDRY_','CUDA_','PYTHONPATH','DECODE_'))}})
                url = 'http://127.0.0.1:'+str(cfg['port'])
                with (directory/'server.log').open('w') as log:
                    start = time.perf_counter()
                    process = subprocess.Popen(command,env=env,cwd=cfg['ember_source'],stdout=log,
                                               stderr=subprocess.STDOUT,start_new_session=True)
                    m.wait_ready(process,url,'ember')
                    startup = time.perf_counter()-start
                    m.request(url,'ember','Continue the alphabet after A, B, C:',8,threading.Barrier(1))
                    warmup = m.wave(url,'ember',case,cfg['gpus']) if case['cache']=='warm' else None
                    if mode.startswith('diagnostic'):
                        with urlopen(url+'/timeline/start') as response:assert json.load(response)['ok']
                    measurement = m.wave(url,'ember',case,cfg['gpus'])
                    if mode.startswith('diagnostic'):
                        with urlopen(url+'/timeline/stop') as response:trace = json.load(response)
                    else:trace=None
                    with urlopen(url+'/stats') as response:stats=json.load(response)
                    expected=json.loads((old/'results/runs'/('round-01-'+case['name']+'-ember')/'summary.json').read_text())
                    assert [q['tokens'] for q in measurement['requests']]==[q['tokens'] for q in expected['measurement']['requests']]
                    assert all(r['cuda_capture_calls']==r['capture_calls']==0 for r in stats['rank_startup'])
                    row=dict(case=case['name'],mode=mode,startup_seconds=startup,measurement=measurement,
                             warmup=warmup,trace=trace,execution_stats=stats,passed=True)
                    m.write(directory/'summary.json',row)
                    rows.append(row)
                    print(json.dumps({'case':case['name'],'mode':mode,'throughput':measurement['output_tokens_per_second'],'passed':True}),flush=True)
                m.stop_server(process,cfg['gpus']);process=None
                if '--nsys' in sys.argv:
                    assert (directory/'trace.nsys-rep').is_file(), 'Nsight produced no report'
        m.write(root/('diagnostic-completed.json'),{'passed':True,'arms':len(rows)})
    finally:
        if process is not None:m.stop_server(process,cfg['gpus'])
        assert not m.gpu_processes(cfg['gpus'])
        released=json.loads(subprocess.check_output(['scheduler','claim','release',claim]))
        m.write(root/'claim-release-diagnostic.json',released)
        m.write(root/'diagnostic-cleanup.json',{'gpu_processes':m.gpu_processes(cfg['gpus']),
                                   'claims_created':[],'claims_released':[],'reserves_cancelled':[]})


if __name__ == '__main__':main()
