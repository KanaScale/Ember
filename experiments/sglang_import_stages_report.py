"""Recheck direct-engine outputs, environment and per-process import progress."""
import hashlib
import json
from pathlib import Path
import sys
from experiments import sglang_import_report as audit
from experiments.sglang_import_plan import PLAN, bench

read = bench.read


def evidence(d):
    name=d.name
    audit.OUT=d.parent
    r=audit.score(name)
    start=read(d/'clock.json')['start']/1e9
    phases={}
    for f in sorted(d.glob('phase-*.jsonl')):
        rows=list(map(json.loads,f.read_text().splitlines()))
        for v in rows:
            v['at']-=start
        phases[f.stem[6:]]=rows
    assert len(phases['engine'])>0
    env=read(d/'command.json')['env']
    base=Path(env['PYTHONPATH'].split(':')[0]).parent
    manifest=read(base/'manifest.json')
    stages=manifest['active']
    if 'roles' in stages:
        assert 'sglang.srt.managers.scheduler' not in phases['engine'][0]['loaded']
        assert 'sglang.srt.managers.detokenizer_manager' in phases['detokenizer'][0]['loaded']
    if 'phases' in stages:
        assert phases['engine'][1]['stage']=='tokenizer_bound'
        assert 'sglang.srt.managers.tokenizer_manager' not in phases['engine'][0]['loaded']
        for i in range(4):
            a,b,c=phases[str(i)]
            rows=list(map(json.loads,(d/f'rank{i}.jsonl').read_text().splitlines()))
            submit=next(v['at'] for v in rows if v['event']=='start')-start
            ready=next(v['data_ready'] for v in rows if v['event']=='join')-start
            assert submit<=a['at']<=b['at']<=c['at']<r['ready']
            assert 'sglang.srt.layers.attention.flashinfer_backend' in b['loaded']
            b['in_transfer']=max(0,min(b['at'],ready)-a['at'])
    r.update(phases=phases,profile=base.name,active=stages,
             source={Path(k).name:v for k,v in manifest['sha256'].items() if 'import_stages.py' in k},
             plan_sha256=hashlib.sha256((base/'manifest.json').read_bytes()).hexdigest())
    return r


def common(d):
    receipt=read(d/'command.json')
    env=receipt['env']
    layer=Path(env['PYTHONPATH'].split(':')[0])
    env['PYTHONPATH']=env['PYTHONPATH'].split(':',1)[1]
    env.pop('SG_PORT_RUN')
    args=read(d/'spec.json')['args']
    for flag in ['--port','--cuda-graph-persistence-config']:
        args[args.index(flag)+1]='-'
    stamp=read(d/'before.json')
    files={k:v for k,v in stamp['sha256'].items() if not Path(k).is_relative_to(d.parent.parent)}
    manifest=read(layer.parent/'manifest.json')
    # Verify extra original sources fingerprinted by the operator variant.
    # It names more external files than P0. No common input may change.
    return env,args,files,manifest['sha256']


def compare(version,names):
    path=PLAN.parent/version/'gpu'
    groups={n:evidence(path/n) for n in names}
    first=groups[names[0]]
    for n,r in groups.items():
        env,args,files,manifest=common(path/n)
        ref,params,prior,m0=common(path/names[0])
        assert env==ref and args==params
        for f in set(files)|set(prior):
            if f in files and f in prior:
                assert files[f]==prior[f], f
            else:
                table, declared=(files,manifest) if f in files else (prior,m0)
                assert table[f]==declared[f]==hashlib.sha256(Path(f).read_bytes()).hexdigest(),f
        for f,h in manifest.items():
            assert read(path/n/'before.json')['sha256'][f]==h, f
        for key in ('commit','status','archive','offsets','output_sha256','source'):
            assert r[key]==first[key],key
        for f in ('prompts.json','versions.json','changes.patch'):
            assert first['hashes'][f]==r['hashes'][f],f
    return groups


if __name__=='__main__':
    version,*names=sys.argv[1:]
    groups=compare(version,names)
    bench.write(PLAN.parent/version/('audit-'+'-'.join(names)+'.json'),groups)
