"""Bounded real-model correctness gate for representative GEMM call recipes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys


def run(root,claim,setup,overlay,adapter):
    repo=Path(__file__).resolve().parent.parent
    sys.path.insert(0,str(repo/'experiments'))
    from run_sglang_custom_ar_screen import allocation,wait_gpus_empty
    from experiments.prepare_sglang_batch_diagnostic import patch
    from experiments.analyze_sglang_controlled_suite import read_arm
    if root.exists():
        raise ValueError('experiment output must be new')
    gpus=['0','1','2','3']
    allocation(claim,gpus,'claim')
    root.mkdir(parents=True)
    worker=Path('/home/kanascale/ember-baselines/sglang-foundry-dep-b8eab/python/sglang/srt/managers/tp_worker.py')
    result=dict(all_passed=False,claim=claim,non_gemm_capture_backed=True)
    paths=[repo/p for p in ['ember/bindings/gemm_calls.py','ember/research/gemm_binding.py',
        'experiments/bind_model_gemm_calls.py','experiments/run_gemm_binding_model.py',
        'experiments/run_sglang_foundry_tp2.py','experiments/sglang_source_preflight.py']]
    paths.extend(adapter.glob('*.so'))
    result['implementation_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    def interrupted(number,frame):
        raise KeyboardInterrupt(f'signal {number}')
    for number in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(number,interrupted)
    try:
        patch(worker)
        os.environ.update(PYTHONPATH=str(overlay)+':'+str(repo),EMBER_BIND_GEMM_CALLS='1',
            EMBER_GEMM_ADAPTER=str(adapter))
        argv=[str(repo/'experiments/run_sglang_foundry_tp2.py'),'--claim-id',claim,'--gpus',*gpus,
            '--model','/home/kanascale/models/Qwen3-32B','--output',str(root/'load'),
            '--sglang-commit','b8eab207d843333be3a5a6739678dd59fe47e89a','--modes','load',
            '--existing-config',str(setup/'candidate.toml'),'--source-manifest',str(setup/'source.json'),
            '--tp4-pull-restore','--single-load-budget','360','--concurrency','1','32','64',
            '--controlled-suite','tp4-boundary','--runs','1']
        sys.argv=argv
        runpy.run_path(argv[0],run_name='__main__')
        arm,stats=read_arm(root/'load/arm0-load')
        reference,_=read_arm(repo/'experiments/runs/tp4-direct-template-2026-11-29a/controlled-1-direct/arm0-load')
        if arm!=reference:
            raise ValueError('GEMM-bound model differs from full qualified outputs/shapes')
        records=[json.loads((setup/f'archive/rank_{r}/gemm-binding-result.json').read_text()) for r in range(4)]
        expected={p['descriptor']:(len(p['calls']),sum(len(c['nodes']) for c in p['calls']))
            for path in (setup/'archive/gemm-calls').glob('*.json')
            for p in [json.loads(path.read_text())]}
        for record in records:
            actual={g['graph']:(g['matrix_calls'],g['nodes']) for g in record['graphs']}
            if actual!=expected:
                raise ValueError('incomplete matrix binding coverage')
        result.update(all_passed=True,correctness=stats,bindings=records)
    finally:
        (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        wait_gpus_empty(gpus)
        release=json.loads(subprocess.check_output(['scheduler','claim','release',claim],text=True))
        (root/'claim-release.json').write_text(json.dumps(release,indent=2)+'\n')
        if worker.with_suffix('.py.ember-batch-original').exists():
            patch(worker,restore=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','setup','overlay'): p.add_argument(name,type=Path)
    p.add_argument('--claim-id',required=True)
    p.add_argument('--adapter',type=Path,default=Path('/home/kanascale/ember-baselines/builds/gemm-resource-view-20261130-copy'))
    a=p.parse_args()
    run(a.root.resolve(),a.claim_id,a.setup.resolve(),a.overlay.resolve(),a.adapter.resolve())
