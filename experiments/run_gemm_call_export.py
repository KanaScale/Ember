"""One bounded SAVE to obtain actual matrix-call/node ownership for TP4."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys


def run(root,claim,budget=480,all_shapes=False,copy_calls=False,semantic_ops=False,missing_graph63=False):
    repo=Path(__file__).resolve().parent.parent
    sys.path.insert(0,str(repo/'experiments'))
    from run_sglang_custom_ar_screen import allocation,wait_gpus_empty
    from experiments.prepare_sglang_batch_diagnostic import patch
    from experiments.analyze_sglang_controlled_suite import read_arm
    gpus=['0','1','2','3']
    worker=Path('/home/kanascale/ember-baselines/sglang-foundry-dep-b8eab/python/sglang/srt/managers/tp_worker.py')
    allocation(claim,gpus,'claim')
    root.mkdir(exist_ok=False,parents=True)
    result=dict(all_passed=False,claim=claim,full_rank_capture_used=True)
    def interrupted(number,frame):
        raise KeyboardInterrupt(f'signal {number}')
    for number in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(number,interrupted)
    try:
        patch(worker)
        os.environ['PYTHONPATH']='/home/kanascale/ember-baselines/overlays/sglang-direct-template:'+str(repo)
        os.environ['EMBER_TRACE_GEMM_CALLS']='1'
        os.environ['EMBER_GEMM_TRACE_INDICES']='all' if all_shapes else '25,63'
        os.environ['EMBER_TRACE_COPY_CALLS']='1' if copy_calls else '0'
        os.environ['EMBER_TRACE_SGLANG_CALLS']='1' if semantic_ops else '0'
        os.environ['EMBER_TRACE_GRAPH63_MISSING']='1' if missing_graph63 else '0'
        argv=[str(repo/'experiments/run_sglang_foundry_tp2.py'),'--claim-id',claim,'--gpus',*gpus,
            '--model','/home/kanascale/models/Qwen3-32B','--output',str(root/'save'),
            '--sglang-commit','b8eab207d843333be3a5a6739678dd59fe47e89a','--modes','save',
            '--source-manifest',str(repo/'experiments/runs/tp4-direct-template-2026-11-29a/direct-source.json'),
            '--tp4-pull-observe','--single-save-budget',str(budget),'--concurrency','1','32','64',
            '--controlled-suite','tp4-boundary','--runs','1']
        result['implementation_sha256']={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (repo/'ember/bindings/gemm_calls.py',repo/'experiments/trace_model_gemm_calls.py',
                      repo/'experiments/trace_graph63_missing_calls.py',
                      repo/'experiments/foundry_tp4_pull_probe.py',repo/'experiments/run_sglang_foundry_tp2.py',Path(__file__))}
        sys.argv=argv
        runpy.run_path(argv[0],run_name='__main__')
        arm,stats=read_arm(root/'save/arm0-save')
        reference,_=read_arm(repo/'experiments/runs/tp4-direct-template-2026-11-29a/controlled-1-direct/arm0-load')
        if arm!=reference:
            raise ValueError('instrumented SAVE differs from qualified model outputs/shapes')
        traces=list((root/'save/archive').glob('rank_*/ember-gemm-calls-*.json'))
        if len(traces)!=(256 if all_shapes else 8):
            raise ValueError('incomplete operator call traces')
        missing_traces=list((root/'save/archive').glob('rank_*/ember-missing-calls-63.json'))
        if missing_graph63 and (len(missing_traces)!=1 or 'rank_0' not in str(missing_traces[0])):
            raise ValueError('representative graph-63 missing-call trace absent')
        result.update(all_passed=True,correctness=stats,trace_files=[str(p.relative_to(root)) for p in traces])
        if missing_graph63:
            result['missing_call_trace']=str(missing_traces[0].relative_to(root))
    finally:
        (root/'export-summary.json').write_text(json.dumps(result,indent=2)+'\n')
        wait_gpus_empty(gpus)
        release=json.loads(subprocess.check_output(['scheduler','claim','release',claim],text=True))
        (root/'claim-release.json').write_text(json.dumps(release,indent=2)+'\n')
        if worker.with_suffix('.py.ember-batch-original').exists():
            patch(worker,restore=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--claim-id',required=True)
    p.add_argument('--budget',type=int,default=480)
    p.add_argument('--all-shapes',action='store_true')
    p.add_argument('--copy-calls',action='store_true')
    p.add_argument('--semantic-ops',action='store_true')
    p.add_argument('--missing-graph63',action='store_true')
    a=p.parse_args()
    run(a.root.resolve(),a.claim_id,a.budget,a.all_shapes,a.copy_calls,a.semantic_ops,a.missing_graph63)
