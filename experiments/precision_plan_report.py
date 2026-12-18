"""Audit the Qwen3-32B W8A8, FP8 KV and mixed sliding/full attention experiments on h20."""
import csv
import json
from hashlib import sha256
from pathlib import Path
import sys

from experiments.service_report import ROOT, PRECISION, OUT, audit, time_local
from experiments.feature_validation import PREV
from experiments.startup_fairness import read, write, summarize


def report(output, int_version='p20i'):
    peers = ROOT,PRECISION,OUT
    leases,proofs,checks,metrics = {},{},{},[]
    for f in sorted(ROOT.glob('precision-*.lease')):
        lease = read(f)['lease']
        done = read(f.with_suffix('.release'))['lease']
        assert done['id']==lease['id'] and done['state']=='released' and not done['active_gpu_ids']
        leases[lease['id']] = dict(job=f.stem,gpus=lease['gpu_ids'],start=time_local(lease['start']),
                                   end=time_local(done['end']),released=True)

    def examine(d):
        proof = audit(d,peers=peers)
        proofs[d.name] = proof
        stamp = read(d/'before.json')
        proof['source_files'] = stamp['sha256']
        proof['status'] = stamp['status']
        proof['complete_sha256'] = read(d/'after.json')['archive']['complete.json']
        proof['shards_sha256'] = sha256(json.dumps(stamp['shards'],sort_keys=True).encode()).hexdigest()
        versions = read(d/'versions.json')
        proof['versions'] = {k:versions[k] for k in ('torch','triton','flashinfer-python')}
        alloc = read(d/'allocation.json')
        lease, = [a for a in alloc['my_allocations'] if a['id'] in leases and
                  set('4567')<=set(a['active_gpu_ids']) and a['state']=='active']
        proof['lease'] = lease['id']
        data = read(d/'engine.json')
        stages = [r['stages'] for r in data['rank_startup']]
        for key in ('optimizations','w8a8','kv_storage','attention_groups','live_kv_buckets','imports'):
            if key in stages[0]:
                proof[key] = [s[key] for s in stages]
        s = read(d/'summary.json')
        start,ready = read(d/'clock.json')['start'],read(d/'marks.json')['ready']
        assert s['ready']==(ready-start)/1e9
        assert not s['preemptions'] and s['groups']==data['memory_budget']['kv_group_limit']
        metrics.append(dict(job=d.name,**s))
        if d.name.endswith('-quality'):
            from experiments.precision_checks import leading_integer, questions
            answers = read(d/'answers.json')
            assert all((a['op'],a['question'],a['gold'])==original and
                       (leading_integer(a['text'])==a['gold'])==a['correct']
                       for a,original in zip(answers,questions(),strict=True))
        if d.name.endswith('-bench'):
            config = proof['configuration']
            assert config['load_device_memory_budget_mib']==32008
            assert read(d/'prompts.json')==read(PREV/'prompts.json')
            assert data['attention_profile']=='shared-compact-tc' and config['operator_resources']
            assert config['weight_packing'] and config['elastic_kv'] and config['decode_reduce_norm']
            assert config['prefill_graphs'] and config['pack_tp_buffers'] and config['worker_prepare_overlap']
            assert 'EMBER_IMPORT_AUDIT' not in proof['flags']
            assert not any(r['graph_materialize']['warmup_forward_calls'] for r in data['rank_startup'])
            rows = read(d/'events.json')
            assert all(s[k]==v for k,v in summarize(rows,start,ready,64).items())
            assert len(rows)==133 and s['steady_tokens']==65536 and s['steps']==1024 and s['inflight']>63.9
            assert s['agree_bf16']==agree(rows,read(PREV/'events.json'))
            samples = [json.loads(line) for line in (d/'memory.jsonl').read_text().splitlines()]
            def peak(a,b):
                return max(x['used_bytes'] for t in samples if a<=t['perf_ns']<=b
                           for x in t['devices'].values())/2**20
            assert peak(start,ready)==s['startup_mib'] and peak(s['begin'],s['end'])==s['request_mib']
            assert all(len(x['compute_pids'])<=1 for t in samples for x in t['devices'].values())
        return proof

    def agree(a,b):
        return sum(x['token_ids']==y['token_ids'] for x,y in zip(a,b,strict=True))

    def deployment(name,source,*,fresh=False,repeat=False):
        folder = PRECISION/(name+'-bench')
        save = PRECISION/(source+'-save')
        proof = examine(folder)
        saved = examine(save) if fresh else audit(save,peers=peers)
        assert proof['archive']==saved['archive']
        assert read(folder/'events.json')[0]['token_ids']==read(save/'first.json')['token_ids']
        if name.endswith('p20base'):
            quality = PRECISION/(name+'-quality')
            assert examine(quality)['archive']==proof['archive']
            values = read(quality/'answers.json')
            assert len(values)==48
            checks[name] = dict(correct=sum(x['correct'] for x in values),
                                missed=[x for x in values if not x['correct']])
        if fresh or repeat:
            load = PRECISION/(name+'-load')
            loaded = examine(load)
            assert proof['archive']==loaded['archive']
            graphs = read(load/'checks.json')
            assert graphs==read(save/'checks.json') and len(graphs)==4
            assert all(len(v['graphs'])==10 and all(g['max_absolute_error']==0 for g in v['graphs'])
                       for v in graphs)
            assert read(load/'first.json')['token_ids']==read(save/'first.json')['token_ids']
            checks[name] = dict(graphs=40,first_tokens=len(read(load/'first.json')['token_ids']))
            if (load/'latent.json').is_file():
                checks[name]['mla'] = read(load/'latent.json')
            for stage in loaded['imports']:
                assert 'ember.cache.latent' not in stage['ready']['loaded']
                assert 'ember.models.w8a8_kernel' not in stage['ready']['loaded']
                assert ('ember.cache.layer_attention' in stage['ready']['loaded'])==('p21' in name)
        if fresh:
            quality = PRECISION/(name+'-quality')
            assert examine(quality)['archive']==proof['archive']
            answers = read(quality/'answers.json')
            assert len(answers)==48
            checks[name]['correct'] = sum(x['correct'] for x in answers)
            checks[name]['missed'] = [x for x in answers if not x['correct']]
            assert read(quality/'summary.json')['correct']==checks[name]['correct']
            dot = read(save/'native-dot.json')
            assert len(dot)==6 and all(t['relative']<.003 for t in dot)
            checks[name]['dot'] = dot
            assert all(r['projections']==256 for r in proof['w8a8'])
        return read(folder/'events.json')

    fp = deployment('fp8-p20base','fp8-p')
    a = deployment('fp8-p20b','fp8-p20b',fresh=True)
    kv = deployment('fp8-p20kv','fp8-p20kv',fresh=True)
    mix = deployment('fp8-p21b','fp8-p21b',fresh=True)
    again = deployment('fp8-p22a','fp8-p20kv',repeat=True)
    assert agree(again,kv)==133
    win = read(PRECISION/'fp8-p21b-save/windows.json')
    assert len(win)==4 and all(v['relative']<.01 for v in win)
    assert all(g==[0,1024] for g in proofs['fp8-p21b-bench']['attention_groups'])
    checks['fp8-p21b']['windows'] = win
    checks['adjacent_matches'] = dict(fp8_dot=agree(fp,a),kv=agree(a,kv),mixed=agree(kv,mix),repeat=agree(kv,again))
    assert checks['fp8-p22a']['mla']['replay_relative']<.02
    for key in ('fp8-p20kv','fp8-p21b','fp8-p22a'):
        assert all(s['dtype']=='float8_e4m3fn' for s in proofs[key+'-bench']['kv_storage'])

    d = ROOT/'native-p19afinal-bench'
    native = examine(d)
    old = ROOT/'native-p19a-bench'
    previous = audit(old,peers=peers)
    assert previous['archive']==native['archive'] and previous['configuration']==native['configuration']
    assert agree(read(old/'events.json'),read(d/'events.json'))==133
    checks['native'] = dict(agree=133,previous=read(old/'summary.json'),current=read(d/'summary.json'))

    if int_version:
        name = 'int8-'+int_version
        baseline = deployment('int8-p20base','int8-p')
        test = deployment(name,name,fresh=True)
        checks['adjacent_matches']['int8_dot'] = agree(baseline,test)
        assert checks[name]['mla']['remapped_replay_relative']<.02
    for kind in (('int8','fp8') if int_version else ('fp8',)):
        by_model = [proof for tag,proof in proofs.items() if tag.startswith(kind+'-') and tag.endswith('-bench')]
        assert len({p['shards_sha256'] for p in by_model})==1
        assert all(p['configuration']|{'archive':None}==by_model[0]['configuration']|{'archive':None}
                   for p in by_model)
    assert len({p['commit'] for p in proofs.values()})==1
    assert all(v['released'] for v in leases.values())
    failed = PRECISION/'fp8-p20a-save'
    assert read(failed/'cleanup.json')==dict(remaining=[],errors=[])
    assert 'cannot cast' in (failed/'server.log').read_text()
    checks['initial_failure'] = dict(job=failed.name,reason='Triton integer padding cast to FP8',cleanup=True)
    for key in ('fp8-p20b','fp8-p20kv','fp8-p21b','int8-'+int_version):
        if key in checks:
            print(key,checks[key]['correct'],'control',checks[key.split('-')[0]+'-p20base']['correct'])
    for r in metrics:
        if r['job'].endswith('-bench'):
            print(r['job'],*[round(r[k],3) for k in ('ready','first','done','steady_tps','request_mib','agree_bf16')])
    print('released claims',len(leases),'agreements',checks['adjacent_matches'])
    if output:
        output.mkdir()
        for name,data in [('gpu-leases',leases),('verification',checks),('evidence',proofs)]:
            write(output/(name+'.json'),data)
        with (output/'timings.csv').open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in metrics for k in r)))
            writer.writeheader()
            writer.writerows(metrics)


if __name__=='__main__':
    report(Path(sys.argv[1]))
