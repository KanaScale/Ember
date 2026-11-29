import hashlib,json,subprocess,zipfile
from pathlib import Path
from experiments.prepare_foundry_direct_template import EXPECTED
repo=Path('/home/kanascale/Ember')
root=repo/'experiments/runs/tp4-direct-template-2026-11-29a'
build=Path('/home/kanascale/ember-baselines/builds/foundry-direct-template-20261129')
source=repo/'experiments/runs/tp4-pull-observe-2026-11-29a/archive'
assert json.loads((root/'model-summary.json').read_text())['all_passed']
assert json.loads((root/'final-arm-claim-release.json').read_text())['lease']['state']=='released'
state=json.loads(subprocess.check_output(['scheduler','status','--gpus','0','1','2','3'],text=True))
assert state['monitor']['fresh'] and not any(state['monitor']['processes'].get(str(i)) for i in range(4))
(root/'final-scheduler-status.json').write_text(json.dumps(state,indent=2))
with (root/'cpp-post-run-check.json').open('w') as out, (root/'cpp-post-run-check.log').open('w') as log:
    subprocess.run([str(root/'cpu-check'),str(root/'archive'),str(source)],check=True,stdout=out,stderr=log)
files=list(p for p in source.rglob('*') if p.is_file())
node_json=[p for p in source.rglob('graph_[0-9]*.json') if p.is_file()]
assert not list((root/'archive').rglob('*.cugraph'))
assert not list((root/'archive').rglob('graph_[0-9]*.json'))
base_bytes=sum(p.stat().st_size for p in files)-sum(p.stat().st_size for p in node_json)
direct_bytes=sum(p.stat().st_size for p in (root/'archive').rglob('*') if p.is_file())
inv=dict(original_bytes=sum(p.stat().st_size for p in files),binary_only_baseline_bytes=base_bytes,
    direct_bytes=direct_bytes,saved_bytes=base_bytes-direct_bytes,saved_percent=100*(1-direct_bytes/base_bytes),
    shared_section_bytes=sum(p.stat().st_size for p in (root/'archive/templates').glob('*.ets')),
    rank_binding_bytes=sum(p.stat().st_size for p in (root/'archive').rglob('*.erb')),
    original_binary_bytes=sum(p.stat().st_size for p in source.rglob('*.cugraph')),
    full_rank_graph_files=0,full_node_json_files=0)
(root/'archive-inventory.json').write_text(json.dumps(inv,indent=2))
sources=['ember/direct_template.py','experiments/prepare_foundry_direct_template.py',
'experiments/direct_template_reader.inc','experiments/direct_template_cpu_check.cpp',
'experiments/prepare_direct_template_model.py','experiments/run_direct_template_model.py',
'experiments/analyze_direct_template_model.py','experiments/sglang_source_preflight.py',
'experiments/inspect_sglang_tp4_archive.py','experiments/foundry_tp4_pull_probe.py',
'experiments/run_sglang_foundry_tp2.py']
current={str(p.relative_to(build)):hashlib.sha256(p.read_bytes()).hexdigest() for directory in ['csrc','include'] for p in (build/directory).rglob('*') if p.is_file()}
current.update({n:hashlib.sha256((build/n).read_bytes()).hexdigest() for n in ['setup.py','CMakeLists.txt']})
record=dict(experiment_files={n:hashlib.sha256((repo/n).read_bytes()).hexdigest() for n in sources},
    cpp_baseline_sources={k:v for k,v in {**current,**EXPECTED}.items() if k!='csrc/EmberDirectTemplate.inc'},
    cpp_direct_sources=current,
    runner_first_nine_arms_sha256=hashlib.sha256((root/'runner-before-deadline-hardening.py').read_bytes()).hexdigest(),
    runner_final_arm_sha256=hashlib.sha256((repo/'experiments/run_sglang_foundry_tp2.py').read_bytes()).hexdigest(),
    note='Baseline rebuilt from hash-pinned pr_exact source snapshot; not claimed identical to prior rc5 wheel. Final arm only changes timeout/cleanup, not model command. Initial controller counted one reader pass; corrected CPU qualification verified both passes without rerunning models.')
(root/'build-provenance.json').write_text(json.dumps(record,indent=2))
with zipfile.ZipFile(root/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(root.glob('*')):
        if p.is_file() and p.suffix in ('.json','.log','.py'):
            z.write(p,p.name)
    for arm in json.loads((root/'model-summary.json').read_text())['arms']:
        for p in (root/arm['key']).rglob('*'):
            if p.is_file() and p.suffix in ('.json','.log'):
                z.write(p,p.relative_to(root))
    for name in ['baseline-build.log','baseline-build-cmake4.log','direct-build.log']:
        z.write(build/name,'build/'+name)
print(json.dumps(inv))
