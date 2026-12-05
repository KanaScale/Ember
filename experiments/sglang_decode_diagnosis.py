"""Profile the qualified SGLang binary/graph; no performance claim from this run."""
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen
from experiments.compare_native_engines import PROMPTS, wave, stop
from experiments.native_tp_fastpath_check import wait_ready


def main():
    root = Path('/home/kanascale/Ember/experiments/runs/decode-bottlenecks-20261204')
    baseline = Path('/home/kanascale/Ember/experiments/runs/load-engine-seven-20261204')
    arm = next(a for a in json.loads((baseline/'summary.json').read_text())['arms']
               if a['engine']=='sglang' and a['mode']=='load')
    env = {k:v for k,v in os.environ.items() if not k.startswith('EMBER_') and k not in ('LD_PRELOAD','FOUNDRY_MODE')}
    env.update(arm['environment'])
    env.update(OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1',SGLANG_ADMIN_API_KEY='ember-local-diagnosis',SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION='0',
               SGLANG_ENABLE_PCIE_IPC_ALLREDUCE='0',TORCHDYNAMO_DISABLE='1',
               SGLANG_JIT_DEEPGEMM_PRECOMPILE='0',NVSHMEM_DISABLE_NCCL='1',
               NCCL_IB_DISABLE='1',NVSHMEM_REMOTE_TRANSPORT='none')
    cmd = arm['command']
    port = cmd[cmd.index('--port')+1]
    url = f'http://127.0.0.1:{port}'
    command = ['nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
               '--cuda-graph-trace=node','--capture-range=cudaProfilerApi','--capture-range-end=stop',
               '--output='+str(root/'sglang-trace'),*cmd]
    with (root/'sglang-diagnosis.log').open('w') as log:
        process = subprocess.Popen(command,env=env,cwd=Path(env['PYTHONPATH'].split(':')[0]).parent,
                                   stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            wait_ready(process,url,time.perf_counter())
            wave(url,'sglang',PROMPTS['long'],1,32)
            with urlopen(Request(url+'/start_profile',data=json.dumps({'activities':['CUDA_PROFILER']}).encode(),
                                 headers={'Content-Type':'application/json','Authorization':'Bearer ember-local-diagnosis'}),timeout=30) as r:
                print(r.read(),flush=True)
            wave(url,'sglang',PROMPTS['long'],1,32)
            with urlopen(Request(url+'/stop_profile',data=b'{}',headers={'Content-Type':'application/json','Authorization':'Bearer ember-local-diagnosis'}),timeout=30) as r:
                print(r.read(),flush=True)
        finally:
            stop(process)


if __name__=='__main__':
    main()
