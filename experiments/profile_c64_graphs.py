"""One diagnostic LOAD on the qualified cumulative baseline; not a performance arm."""
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile


def main():
    root = Path(sys.argv[1]).resolve()
    runs = root.parent
    source = root / 'source'
    source.mkdir()
    with tarfile.open(runs/'prefill-kv-only-20261207/candidate.tar.gz') as archive:
        archive.extractall(source, filter='data')
    harness = source/'experiments/compare_c64_stock_load.py'
    code = harness.read_text().replace('        responses = generate(prompts)',
        "        import torch\n        torch.cuda.nvtx.range_push('EMBER_C64')\n"
        "        responses = generate(prompts)\n        torch.cuda.nvtx.range_pop()")
    harness.write_text(code)
    old = json.loads((runs/'prefill-warp-20261207/identity.json').read_text())
    env = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_','FOUNDRY_','SGLANG_'))
           and k not in ('PYTHONPATH','LD_PRELOAD')}
    env.update(old['env'])
    env['PYTHONPATH'] = f'{source}:{runs}/restore-native-pipeline-20261204/runtime-v4'
    assert env['CUDA_VISIBLE_DEVICES'] == '4,5,6,7'
    state = json.loads(subprocess.check_output(['scheduler','status','--gpus','4','5','6','7']))
    now = datetime.fromisoformat(state['now'])
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert not any(state['monitor']['processes'].values())
    lease = next(a for a in state['my_allocations'] if set(a['active_gpu_ids']) >= {'4','5','6','7'}
                 and a['state']=='active' and datetime.fromisoformat(a['start'])<=now
                 and (datetime.fromisoformat(a['end'])-now).total_seconds()>300)
    (root/'scheduler-before.json').write_text(json.dumps(state,indent=2))
    args = json.loads((runs/'prefill-warp-20261207/commands.json').read_text())[1]['args']
    args[1] = str(harness)
    args[args.index('--out')+1] = str(root/'profile-load')
    args.remove('--verify-relay')
    command = ['nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
               '--cuda-graph-trace=node','--output='+str(root/'trace'),*args]
    (root/'command.json').write_text(json.dumps({'command':command,'env':old['env'],
        'allocation':lease,'purpose':'diagnostic only'},indent=2))
    proc = None
    try:
        with (root/'profile-driver.log').open('w') as log:
            proc = subprocess.Popen(command,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,
                                    start_new_session=True)
            proc.wait(timeout=300)
        assert proc.returncode == 0, 'profile failed'
    finally:
        if proc is not None:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        (root/'cleanup.json').write_text(json.dumps({'group':proc.pid if proc else None,
            'claims_created':[],'reserves_cancelled':[],
            'gpu_processes':subprocess.check_output(['nvidia-smi','-i','4,5,6,7',
                '--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()},indent=2))


if __name__=='__main__':main()
