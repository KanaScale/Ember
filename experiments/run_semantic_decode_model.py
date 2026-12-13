"""Bounded Qwen3 TP4 attention-resource preparation experiment; h20 only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys


def run(root, claim, phase):
    repo = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo/'experiments'))
    from run_sglang_custom_ar_screen import allocation, wait_gpus_empty
    from experiments.prepare_sglang_batch_diagnostic import patch
    from experiments.analyze_sglang_controlled_suite import read_arm
    from experiments.run_direct_template_model import direct_view_count
    worker = Path('/home/kanascale/ember-baselines/sglang-foundry-dep-b8eab/python/sglang/srt/managers/tp_worker.py')
    previous = repo/'experiments/runs/tp4-direct-template-2026-11-29a'
    gpus = ['0','1','2','3']
    allocation(claim, gpus, 'claim')
    os.environ['PYTHONPATH']='/home/kanascale/ember-baselines/overlays/sglang-direct-template:'+str(repo)
    os.environ['EMBER_FOUNDRY_BINARY_AUDIT']='1'
    result = dict(phase=phase, claim=claim, all_passed=False, arms=[],
        implementation_sha256={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [repo/'ember/research/decode_resources.py', repo/'experiments/semantic_decode_preparation.py',
                      repo/'experiments/foundry_tp4_pull_probe.py', Path(__file__)]})
    root.mkdir(exist_ok=True, parents=True)
    summary_path=root/f'{phase}-summary.json'
    if summary_path.exists():
        raise ValueError('experiment phase output must be new')
    def interrupted(number, frame):
        raise KeyboardInterrupt(f'signal {number}')
    for number in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(number, interrupted)
    try:
        if phase == 'controlled':
            patch(worker)
        else:
            if not json.loads((root/'controlled-summary.json').read_text())['all_passed']:
                raise ValueError('controlled correctness must pass before timing')
        modes = ['observe','bind'] if phase == 'controlled' else ['observe','bind','bind','observe']
        for i, mode in enumerate(modes):
            output=root/f'{phase}-{i}-{mode}'
            os.environ['EMBER_DECODE_RESOURCES']=mode
            os.environ['EMBER_DECODE_RESOURCE_OUTPUT']=str(output/'resources')
            if mode=='bind':
                os.environ['EMBER_DECODE_RESOURCE_REFERENCE']=str(root/'controlled-0-observe/resources')
            else:
                os.environ.pop('EMBER_DECODE_RESOURCE_REFERENCE',None)
            argv=[str(repo/'experiments/run_sglang_foundry_tp2.py'),'--claim-id',claim,
                '--gpus',*gpus,'--model','/home/kanascale/models/Qwen3-32B', '--output',str(output),
                '--sglang-commit','b8eab207d843333be3a5a6739678dd59fe47e89a','--modes','load',
                '--existing-config',str(previous/'direct.toml'),'--source-manifest',str(previous/'direct-source.json'),
                '--tp4-pull-restore','--single-load-budget','240','--concurrency','1','32','64']
            if phase=='controlled':
                argv+=['--controlled-suite','tp4-boundary','--runs','1']
            elif phase=='startup':
                argv+=['--smoke','--startup-probe','--runs','1']
            else:
                argv+=['--runs','3']
            print(f'BEGIN {phase}-{i}-{mode}',flush=True)
            sys.argv=argv
            runpy.run_path(argv[0],run_name='__main__')
            summary=json.loads((output/'summary.json').read_text())
            if not summary['all_passed']:
                raise ValueError('model requests failed')
            log=(output/'arm0-load/server.log').read_text()
            direct_view_count(log)
            bindings=[json.loads((output/f'resources/rank-{rank}.json').read_text()) for rank in range(4)]
            recipes=[[r['identity'] for r in x['bindings']] for x in bindings]
            if any(r!=recipes[0] for r in recipes):
                raise ValueError('ranks do not share one semantic preparation recipe')
            if phase=='controlled':
                arm,stats=read_arm(output/'arm0-load')
                old,_=read_arm(previous/'controlled-1-direct/arm0-load')
                if arm != old:
                    raise ValueError('full outputs/EOS/actual shapes differ from qualified direct Runtime')
            record=dict(key=output.name,mode=mode,model=summary['arms'][0],
                initial_plan_calls=[b['initial_plan_calls'] for b in bindings],
                initialize_seconds=[b['initialize_seconds'] for b in bindings])
            result['arms'].append(record)
            summary_path.write_text(json.dumps(result,indent=2)+'\n')
            print('PASS '+output.name,flush=True)
        result['all_passed']=True
    finally:
        summary_path.write_text(json.dumps(result,indent=2)+'\n')
        wait_gpus_empty(gpus)
        release=json.loads(subprocess.check_output(['scheduler','claim','release',claim],text=True))
        (root/f'{phase}-claim-release.json').write_text(json.dumps(release,indent=2)+'\n')
        if worker.with_suffix('.py.ember-batch-original').exists():
            patch(worker,restore=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--claim-id',required=True)
    p.add_argument('--phase',choices=['controlled','startup','performance'],required=True)
    a=p.parse_args()
    run(a.root.resolve(),a.claim_id,a.phase)
