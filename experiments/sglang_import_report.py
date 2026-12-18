"""Recompute SGLang import-plan measurements from the direct-engine evidence."""
import hashlib
import json
from pathlib import Path
import re
import sys

from experiments.sglang_import_plan import OUT, PLAN, bench
from experiments.sglang_port_report import timings
from experiments.external_startup import verify_log

read = bench.read


def score(name):
    d = OUT/name
    s = read(d/'summary.json')
    cmd = read(d/'command.json')
    plan = cmd['import_plan'] == 'plan'
    before = read(d/'before.json')
    assert before == read(d/'after.json')
    assert read(d/'cleanup.json') == {'remaining': [], 'errors': []}
    assert read(d/'cache.json')['all_resident'] and not s['mismatches'] and not s['text_misses']
    assert cmd['cpu'] == list(range(90,180)) and cmd['env']['CUDA_VISIBLE_DEVICES']=='4,5,6,7'
    assert cmd['env']['SG_PORT_STAGE']=='pipeline' and cmd['env']['SG_PORT_CUDART']
    verify_log('C',False,d)
    c = read(d/'clock.json')['start']
    events = read(d/'events.json')
    assert len(events)==133
    refs = {t['prompt_sha256']:t for t in read(bench.TP4/'evidence/tokens.json')}
    for text,row in zip(read(d/'prompts.json'),events,strict=True):
        ref = refs[bench.digest(text)]
        assert row['token_ids']==ref['token_ids'] and bench.digest(row['text'])==ref['text_sha256']
    m = read(d/'marks.json')
    assert all(s[k]==v for k,v in bench.summarize(events,c,m['ready'],64).items())
    assert s['steady_tokens']==65536 and s['steps']==1024
    memory = list(map(json.loads,(d/'memory.jsonl').read_text().splitlines()))
    def peak(lo,hi):
        return max(dev['used_bytes'] for point in memory if lo<=point['perf_ns']<=hi
                   for dev in point['devices'].values())/2**20
    assert s['request_mib']==peak(s['begin'],s['end'])<=32768
    assert s['startup_mib']==peak(c,m['ready'])<=32768
    log = (d/'server.log').read_text(errors='replace')
    assert 'fallback to native capture' not in log.lower()
    offsets = {}
    for rank,k,v in re.findall(r'TP(\d+) PID\d+\].*?alloc_offset\[([^\]]+)\]=(\d+)',log):
        offsets.setdefault(rank,{})[k]=int(v)
    assert len(offsets)==4 and all('after_load_all_graphs' in x for x in offsets.values())
    ranks = timings(d,c/1e9,'pipeline',s['ready'])
    selections = []
    for f in sorted(d.glob('rank*.jsonl')):
        x, = [e for e in map(json.loads,f.read_text().splitlines()) if e['event']=='imports_bound']
        assert x['model']=='sglang.srt.models.qwen3'
        assert bool(x['hf_hits'])==plan and x['default_scan'] != plan
        selections.append(x)
    assert len(selections)==4 and all(x['hf_hits']==(2 if plan else 0) for x in selections)
    active = [int(n) for n in re.findall(r'#running-req:\s*(\d+)',log)]
    warnings = [l[:200] for l in log.splitlines() if 'server_args=' not in l and
                ('retract' in l.lower() or 'preempt' in l.lower())]
    data = {k:s[k] for k in ['ready','first','done','steady_tps','batch_tps','inflight','request_mib','startup_mib','steady_tokens']}
    data.update(import_s=(m['imports']-m['import_begin'])/1e9,construct=(m['construct']-c)/1e9,
                ttft=s['first']-s['ready'],max_running=max(active),preemption_warnings=warnings,
                last={k:max(t[k] for t in ranks) for k in ['spawn','context','imports','dispatch','bind','start','data_ready','model','graphs','restored','join']},
                selections=selections, offsets=offsets, commit=before['commit'],status=before['status'],
                archive=bench.digest(json.dumps(before['archive'],sort_keys=True)),
                graph_restore=[float(v) for v in re.findall(r'Loaded 7 SGLang graphs in ([0-9.]+)s',log)],
                output_sha256=bench.digest(json.dumps([(x['token_ids'],x['text']) for x in events])),
                n=len(events), hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir() if f.is_file()})
    assert len(data['graph_restore'])==4
    print(name,{k:round(v,4) for k,v in data.items() if isinstance(v,(float,int))},'alerts',len(warnings))
    print('last', {k:round(v,4) for k,v in data['last'].items()})
    print('selection',selections[0], 'graph',data['graph_restore'])
    return data


def compare(names):
    groups = {name:score(name) for name in names}
    first = groups[names[0]]
    def source(n):
        folder = OUT/n
        stamp = read(folder/'before.json')
        # The offline report was added after the first pair. It isn't imported by LOAD.
        state = [s for s in stamp['status'].splitlines() if s != '?? experiments/sglang_import_report.py']
        files = {k:v for k,v in stamp['sha256'].items() if not Path(k).is_relative_to(folder)}
        return state, files
    for name,item in groups.items():
        assert source(name)==source(names[0])
        for k in ['commit','archive','output_sha256','offsets']:
            assert first[k]==item[k], k
        for f in ['versions.json','prompts.json','changes.patch']:
            assert first['hashes'][f]==item['hashes'][f], f
        a,b = [read(OUT/n/'spec.json')['args'] for n in [names[0],name]]
        for arg in (a,b):
            for key in ['--port','--cuda-graph-persistence-config']:
                arg[arg.index(key)+1]='-'
        assert a==b
        envs=[]
        for n in [names[0],name]:
            env = read(OUT/n/'command.json')['env']
            env.pop('SG_PORT_RUN')
            env.pop('SGLANG_EXTERNAL_MODEL_PACKAGE',None)
            env['PYTHONPATH']=env['PYTHONPATH'].removeprefix(str(PLAN)+':')
            envs.append(env)
        assert envs[0]==envs[1]
    return groups


if __name__ == '__main__':
    groups = compare(sys.argv[1:])
    bench.write(OUT.parent/('analysis-'+'-'.join(groups)+'.json'),groups)
