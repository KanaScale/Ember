"""Recalculate the fixed-configuration h20 experiments using the original clocks and NVML traces."""
import csv
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sys

from experiments.feature_report import audit
from experiments.feature_validation import PRECISION as A, OUT, PREV, FORMATS
from experiments.startup_fairness import read, write, summarize
from experiments.precision_checks import questions, leading_integer


def lease_report():
    def local(value):
        return datetime.fromisoformat(value).astimezone(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    rows = []
    for p in A.glob('*.lease'):
        orig = read(p)['lease']
        end = read(p.with_suffix('.release'))['lease']
        assert orig['id'] == end['id'] and end['state']=='released' and not end['active_gpu_ids']
        rows.append(dict(task=p.stem, id=orig['id'], gpus=orig['gpu_ids'],
                         start=local(orig['start']), released=local(end['end'])))
    return sorted(rows,key=lambda r:r['start'])


def main(out, vision):
    out.mkdir()
    proof = {}
    quality, rows = {}, []
    def inspect(folder):
        rec = audit(folder, peers=(OUT,A))
        proof[folder.name] = rec
        s = read(folder/'summary.json')
        assert rec['commit'].startswith('7d4aca8')
        if rec['configuration']['mode']=='load':
            assert rec['configuration']['load_device_memory_budget_mib']==32008
            rec['planned'] = read(folder/'engine.json')['planned_batch_sizes']
        assert s['preemptions']==0
        return s
    for name in ('native-r','q4-c',*(k+'-p' for k in FORMATS)):
        folder = A/(name+'-quality')
        s = inspect(folder)
        answers = read(folder/'answers.json')
        assert [(r['op'],r['question'],r['gold']) for r in answers] == list(questions())
        assert sum(r['correct'] for r in answers) == s['correct']
        for r in answers:
            r['original_score'] = r['correct']
            r['integer'] = leading_integer(r['text'])
            r['correct'] = r['integer']==r['gold']
        quality[name] = answers
    base = read(PREV/'events.json')
    for k in FORMATS:
        path = lambda stage: A/f'{k}-p-{stage}'
        for stage in ('save','load','bench'):
            s = inspect(path(stage))
        assert len({proof[path(t).name]['archive'] for t in ('save','load','bench','quality')})==1
        assert read(path('save')/'checks.json')==read(path('load')/'checks.json')
        assert read(path('bench')/'prompts.json')==read(PREV/'prompts.json')
        start = read(path('bench')/'clock.json')['start']
        ready = read(path('bench')/'marks.json')['ready']
        events = read(path('bench')/'events.json')
        assert read(path('save')/'first.json')['token_ids']==read(path('load')/'first.json')['token_ids']==events[0]['token_ids']
        assert all(s[key]==v for key,v in summarize(events,start,ready,64).items())
        assert s['steady_tokens']==65536 and s['steps']==1024 and s['inflight']>63.9
        assert s['agree_bf16']==sum(i['token_ids']==j['token_ids'] for i,j in zip(events,base,strict=True))
        memory = [json.loads(line) for line in (path('bench')/'memory.jsonl').read_text().splitlines()]
        def peak(lo,hi):
            return max(d['used_bytes'] for t in memory if lo<=t['perf_ns']<=hi for d in t['devices'].values())/2**20
        assert peak(start,ready)==s['startup_mib'] and peak(s['begin'],s['end'])==s['request_mib']
        rows.append(dict(model=k,**{key:s[key] for key in (
            'ready','first','done','steady_tps','startup_mib','request_mib','inflight','preemptions','agree_bf16')}))
    for stage in ['quality','bench']:
        def tokens(kind):
            f = 'answers.json' if stage=='quality' else 'events.json'
            key = 'tokens' if stage=='quality' else 'token_ids'
            return [r[key] for r in read(A/f'{kind}-p-{stage}'/f)]
        assert tokens('awq')==tokens('gptq')
    native = OUT/'native-f-bench'
    s = inspect(native)
    assert s['agree_bf16']==133 and s['steady_tokens']==65536 and s['inflight']>63.9
    assert all(r['token_ids']==b['token_ids'] for r,b in zip(read(native/'events.json'),base,strict=True))
    assert all(s[key]==v for key,v in summarize(read(native/'events.json'),read(native/'clock.json')['start'],
                                               read(native/'marks.json')['ready'],64).items())
    rows.insert(0, dict(model='native', **{key:s[key] for key in rows[0] if key!='model'}))
    print(rows)
    with (out/'timings.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write(out/'answers.json',quality)
    write(out/'fp8-device.json',read(A/'fp8-p-quality/fp8-device.json'))
    for name, data in quality.items():
        pairs = [(a['correct'], b['correct']) for a,b in zip(quality['native-r'],data)]
        print(name,[sum(r['correct'] for r in data if r['op']==op) for op in ['+','-','*','lookup']],
              'lost',pairs.count((True,False)),'gained',pairs.count((False,True)))
    write(out/'gpu-leases.json',lease_report())
    def vlm(stage):
        return A/('llava-'+vision+'-'+stage)
    for stage in ('save','load','images','images16'):
        v = inspect(vlm(stage))
    assert len({proof[vlm(t).name]['archive'] for t in ('save','load','images','images16')})==1
    assert read(vlm('save')/'checks.json')==read(vlm('load')/'checks.json')
    sem = read(vlm('load')/'vision.json')
    assert [r['tokens'] for r in sem]==[r['tokens'] for r in read(vlm('save')/'vision.json')]
    assert sem[0]['tokens']==sem[4]['tokens']
    log = read(vlm('images16')/'concurrent.json')
    rows = log['rows']
    ts = sorted(t for r in rows for t in r['stamps'])
    assert len(rows)==16 and all(len(r['tokens'])==256 for r in rows)
    assert v['steady_tps']==2048e9/(ts[3071]-ts[1023])
    assert v['wall_tps']==len(ts)*1e9/log['elapsed']
    concurrent = {}
    for key in ('images', 'images16'):
        folder = vlm(key)
        data = read(folder/'concurrent.json')
        packets = data['rows']
        stamps = sorted(t for r in packets for t in r['stamps'])
        s = read(folder/'summary.json')
        assert (s['begin'],s['end']) == (stamps[1023],stamps[3071])
        assert s['steady_tps']==2048e9/(stamps[3071]-stamps[1023])
        assert all(r['text'].splitlines()[0].strip().lower()==r['color'] for r in packets+data['warm'])
        depth = [sum(r['encoded']<=t<r['end'] for r in packets) for t in stamps[1024:3072]]
        concurrent[key] = dict(summary=s, min_at_token=min(depth), max_at_token=max(depth),
                               planned=proof[folder.name]['planned'], **data)
        if key=='images16':
            assert max(depth)==4 and '4' in concurrent[key]['planned']
    write(out/'vision.json',dict(answers=sem, concurrent=concurrent))
    print(v, [(r['pred'],r['gold']) for r in sem])
    write(out/'evidence.json',proof)


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
