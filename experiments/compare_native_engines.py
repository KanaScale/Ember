"""Small same-host end-to-end comparison, with raw SSE timings and outputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from urllib.request import Request, urlopen


PROMPTS = {
    'short': 'The capital of France is',
    'long': 'Continue this ordered list of colors: red, orange, yellow, green, blue, indigo, violet. Next colors:',
}


def generate(url, engine, prompt, length, barrier=None):
    payload = ({'prompt': prompt, 'max_new_tokens': length} if engine == 'ember' else
               {'text': prompt, 'sampling_params': {'temperature': 0, 'max_new_tokens': length,
                                                   'ignore_eos': True}, 'stream': True})
    path = '/generate_stream' if engine == 'ember' else '/generate'
    request = Request(url+path, data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
    if barrier:
        barrier.wait(timeout=30)
    start = time.perf_counter()
    tokens, arrivals, events = [], [], []
    metadata={}
    done = False
    with urlopen(request, timeout=90) as response:
        for raw in response:
            if not raw.startswith(b'data: '):
                continue
            data = raw[6:].strip()
            if data == b'[DONE]':
                done = True
                break
            obj = json.loads(data)
            metadata=obj.get('meta_info',metadata)
            if 'error' in obj:
                raise RuntimeError(obj['error'])
            current = obj['output_ids']
            if current[:len(tokens)] != tokens or len(current) < len(tokens):
                raise AssertionError('noncumulative token output')
            now = time.perf_counter()
            events.append({'seconds':now-start, 'tokens':len(current)})
            arrivals.extend([now-start] * (len(current)-len(tokens)))
            tokens = current
    end = time.perf_counter()
    if not done or len(tokens) != length or any(not isinstance(t,int) or not 0 <= t < 151936 for t in tokens):
        raise AssertionError('invalid/incomplete fixed-length output')
    return {'tokens':tokens, 'events':events, 'ttft_seconds':arrivals[0],
            'tpot_seconds':(arrivals[-1]-arrivals[0])/(length-1),
            'total_seconds':end-start, 'start':start, 'end':end, 'server_metadata':metadata}


def wave(url, engine, prompt, count, length):
    barrier = threading.Barrier(count+1)
    with ThreadPoolExecutor(max_workers=count) as pool:
        futures = [pool.submit(generate,url,engine,prompt,length,barrier) for _ in range(count)]
        barrier.wait(timeout=30)
        results = [f.result() for f in futures]
    duration = max(r['end'] for r in results)-min(r['start'] for r in results)
    return {'requests':results, 'makespan_seconds':duration, 'output_tokens_per_second':count*length/duration}


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
    deadline=time.monotonic()+20
    while time.monotonic()<deadline:
        output=subprocess.check_output(['nvidia-smi','--id='+os.environ['CUDA_VISIBLE_DEVICES'],
            '--query-compute-apps=pid','--format=csv,noheader'],text=True)
        if not output.strip():
            return
        time.sleep(0.5)
    raise RuntimeError('GPU processes remain after stopping this server')


def serve_ember(args):
    from ember.cli import _serve
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    engine=DistributedEngine(ParallelConfig(args.model,world_size=4,mode=args.mode,archive=args.archive,
        max_batch=4,max_context=64,num_blocks=32,attention='flashinfer'),log_dir=args.output/'workers')
    engine.tokenizer.eos_token_id=None  # Benchmark-only fixed length, matching ignore_eos.
    (args.output/'startup.json').write_text(json.dumps(engine.profile_report(),indent=2))
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    _serve(engine,'127.0.0.1',args.port)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    parser.add_argument('--archive',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--port',type=int,default=31974)
    parser.add_argument('--serve-ember',action='store_true')
    parser.add_argument('--mode',default='native')
    args=parser.parse_args()
    if args.serve_ember:
        serve_ember(args)
        return
    args.output.mkdir(parents=True,exist_ok=False)
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    prompt_lengths={key:len(tokenizer.encode(p,add_special_tokens=True)) for key,p in PROMPTS.items()}
    assert all(n+32-1<=64 for n in prompt_lengths.values())
    summary={'hostname':socket.gethostname(),'prompt_lengths':prompt_lengths,'prompts':PROMPTS,
             'measurement':'same-host HTTP SSE, perf_counter', 'arms':[]}
    env=os.environ.copy()
    for key in list(env):
        if key.startswith('EMBER_') or key in ('LD_PRELOAD','FOUNDRY_MODE'):
            env.pop(key)
    env.update(OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1',SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION='0',
               SGLANG_ENABLE_PCIE_IPC_ALLREDUCE='0',TORCHDYNAMO_DISABLE='1',
               SGLANG_JIT_DEEPGEMM_PRECOMPILE='0',NVSHMEM_DISABLE_NCCL='1',NCCL_IB_DISABLE='1',
               NVSHMEM_REMOTE_TRANSPORT='none')
    order=[('ember','native'),('sglang','native'),('ember','load'),
           ('ember','load'),('sglang','native'),('ember','native')]
    for index,(kind,mode) in enumerate(order):
        directory=args.output/f'{index+1}-{kind}-{mode}'
        directory.mkdir()
        status=json.loads(subprocess.check_output(['/usr/local/bin/scheduler','status','--gpus','4','5','6','7']))
        (directory/'allocation-before.json').write_text(json.dumps(status,indent=2))
        now=datetime.now(timezone.utc)
        assert any(set(('4','5','6','7')).issubset(set(a.get('active_gpu_ids',[])))
                   and a['state']=='active' and datetime.fromisoformat(a['start'])<=now
                   and (datetime.fromisoformat(a['end'])-now).total_seconds()>420
                   for a in status.get('my_allocations',[])), 'allocation no longer covers an arm'
        assert not subprocess.check_output(['nvidia-smi','--id=4,5,6,7','--query-compute-apps=pid',
                                           '--format=csv,noheader'],text=True).strip(), 'GPUs occupied'
        # Refuse to mistake an unrelated service for the process we start.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            probe.bind(('127.0.0.1',args.port))
        if kind=='ember':
            command=[sys.executable,'-m','experiments.compare_native_engines','--serve-ember',
                     '--model',args.model,'--archive',args.archive,'--mode',mode,
                     '--output',str(directory),'--port',str(args.port)]
        else:
            command=[sys.executable,'-m','sglang.launch_server','--model-path',args.model,
                '--tp-size','4','--host','127.0.0.1','--port',str(args.port),'--dtype','bfloat16',
                '--context-length','64','--max-running-requests','4','--max-total-tokens','512',
                '--mem-fraction-static','0.6','--disable-radix-cache','--attention-backend','flashinfer',
                '--cuda-graph-backend-decode','full','--cuda-graph-backend-prefill','disabled',
                '--cuda-graph-max-bs-decode','4','--cuda-graph-bs-decode','1','2','4',
                '--stream-interval','1','--random-seed','0']
        record={'engine':kind,'mode':mode,'command':command,'cases':[]}
        summary['arms'].append(record)
        process=None
        try:
            with (directory/'server.log').open('w') as log:
                start=time.perf_counter()
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                url=f'http://127.0.0.1:{args.port}'
                deadline=time.monotonic()+300
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f'{kind} exited before ready: {directory}')
                    try:
                        with urlopen(url+'/health',timeout=1) as response:
                            if response.status==200:
                                break
                    except Exception:
                        pass
                    if time.monotonic()>deadline:
                        raise TimeoutError('server readiness timeout')
                    time.sleep(0.05)
                record['startup_seconds']=time.perf_counter()-start
                record['canary']=generate(url,kind,PROMPTS['short'],8)
                record['canary_text']=tokenizer.decode(record['canary']['tokens'])
                if kind=='ember' and mode=='load':
                    startup=json.loads((directory/'startup.json').read_text())
                    assert all(r['cuda_capture_calls']==0 for r in startup['execution']['rank_startup'])
                for prompt_name,prompt in PROMPTS.items():
                    for count in (1,4):
                        warmup=wave(url,kind,prompt,count,32)
                        runs=[wave(url,kind,prompt,count,32) for _ in range(5)]
                        requests=[r for run in runs for r in run['requests']]
                        record['cases'].append({'prompt':prompt_name,'concurrency':count,'warmup':warmup,'runs':runs,
                            'median_ttft_ms':statistics.median(r['ttft_seconds'] for r in requests)*1000,
                            'median_tpot_ms':statistics.median(r['tpot_seconds'] for r in requests)*1000,
                            'median_output_tokens_per_second':statistics.median(r['output_tokens_per_second'] for r in runs),
                            'repeated_output_equal':all(r['tokens']==warmup['requests'][0]['tokens'] for r in requests)})
                        (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
                record['passed']=True
                print(f'{index+1} {kind} {mode}: ready={record["startup_seconds"]:.3f}s',flush=True)
        finally:
            if process:
                stop(process)
            (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    summary['passed']=True
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
