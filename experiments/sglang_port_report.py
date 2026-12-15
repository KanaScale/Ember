"""Audit the SGLang port using the existing direct-engine clocks on h20."""
import csv
import json
import re

from experiments.sglang_port import OUT
from experiments import startup_fairness_report as audit
from experiments.startup_fairness import ROOT, read, write
from experiments.external_startup import kv

RESULT = ROOT / 'experiments/results' / OUT.name
FIG = ROOT / 'docs/figures/2026-12-14-sglang-port'
NAMES = ['original', 'parallel_rank', 'indexed', 'pipeline', 'ember', 'pipeline_r', 'indexed_r', 'device', 'bound']


def timings(p, start, stage, ready):
    result = []
    for rank in range(4):
        path = p/f'rank{rank}.jsonl'
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        assert all(x['rank']==rank for x in lines)
        t = {x['event']:x['at']-start for x in lines}
        assert 0 < t['spawn'] < t['imports'] <= t['dispatch'] < t['model'] < t['graphs'] < t['restored'] < ready
        if stage != 'parallel':
            rec, = [x for x in lines if x['event']=='join']
            assert rec['nbytes']==16382076928 and rec['descriptors']==707 and rec['nchunks']==717
            t.update(data_ready=rec['data_ready']-start, reason=rec['reason'],
                     wait=t['join']-(rec['wait_begin']-start), nbytes=rec['nbytes'])
            assert 0 < t['start'] <= t['data_ready'] <= t['join'] < ready
            t['transfer'] = t['data_ready'] - t['start']
            if stage=='indexed':
                assert t['join'] <= t['model'] and rec['reason']=='loader'
            else:
                assert rec['reason']=='handover' and t['restored'] <= t['join']
                t['during_kv_attention'] = max(0, min(t['data_ready'], t['graphs']) - t['model'])
                t['during_graph_setup'] = max(0, min(t['data_ready'], t['restored']) - t['graphs'])
        result.append(t)
    return result


def check(name):
    p = OUT / name
    r, stages, receipt = audit.score(p)
    r['run'] = name
    command = read(p/'command.json')
    assert command['cpu'] == list(range(90,180))
    assert r['n']==133 and r['steps']==1024 and r['inflight']>63.9 and r['steady_tokens']==65536
    assert r['gpu']=='4,5,6,7' and r['startup_mib'] <= 32768
    assert all(len(dev['compute_pids'])<=1 for row in audit.samples(p) for dev in row['devices'].values())
    data = dict(measurements=r, stages=stages, evidence=receipt)
    if r['arm']=='E':
        assert r['groups']==449 and not r['preemptions'] and len(stages['buckets'])==10
        return None, data
    assert r['arm']=='C'
    args = read(p/'spec.json')['args']
    args[args.index('--port')+1] = 'port'
    args[args.index('--cuda-graph-persistence-config')+1] = 'foundry.toml'
    assert args[args.index('--max-total-tokens')+1]=='163840'
    log = (p/'server.log').read_text(errors='replace')
    assert 'fallback to native capture' not in log.lower()
    offsets = {}
    for rank,k,v in re.findall(r'TP(\d+) PID\d+\].*?alloc_offset\[([^\]]+)\]=(\d+)',log):
        offsets.setdefault(rank,{})[k]=int(v)
    assert len(offsets)==4 and all('after_load_all_graphs' in x for x in offsets.values())
    data['offsets'] = offsets
    data['graph_restore_s'] = [float(v) for v in re.findall(r'Loaded 7 SGLang graphs in ([0-9.]+)s', log)]
    assert len(data['graph_restore_s'])==4
    assert 'LOAD cursor' not in log
    data['max_running'] = max(map(int,re.findall(r'#running-req: (\d+)',log)))
    data['preemption_warnings'] = sum(('preempt' in line.lower() or 'retract' in line.lower())
                                      for line in log.splitlines() if 'server_args=' not in line)
    env = command['env']
    stage = env.get('SG_PORT_STAGE','original')
    kind = name.split('_')[0]
    assert stage == {'bound':'indexed','device':'pipeline'}.get(kind,kind)
    assert ('SG_PORT_CUDART' in env) == (kind in ('bound','device'))
    if stage!='original':
        data['ranks'] = timings(p, read(p/'clock.json')['start']/1e9, stage, r['ready'])
        if 'SG_PORT_CUDART' in env:
            assert all(0 < t['context'] < t['dispatch'] for t in data['ranks'])
        for f in p.glob('rank*.jsonl'):
            receipt['files'][f.name] = kv.digest(f)
    env = {k:v for k,v in env.items() if not k.startswith('SG_PORT_') and k!='PYTHONPATH'}
    common = (args, env, offsets, receipt['archive_digest'], receipt['files']['versions.json'],
              receipt['files']['prompts.json'], receipt['commit'], receipt['files']['changes.patch'])
    return common, data



def collect():
    runs = {}
    initial = None
    for name in NAMES:
        common, data = check(name)
        if common is not None:
            if initial is None:
                initial = common
            assert common == initial, [i for i, (a,b) in enumerate(zip(common, initial)) if a!=b]
        runs[name] = data
        r = data['measurements']
        for file in ('sglang_port.py', 'sglang_port_workers.py'):
            path = str(ROOT/'experiments'/file)
            data['evidence'][file] = read(OUT/name/'before.json')['sha256'].get(path)
        if 'ranks' in data and 'bind' in data['ranks'][0]:
            split = max(t['bind'] for t in data['ranks'])
            data['last_bind_start'] = split
            data['remaining'] = r['done'] - split
        assert data['evidence']['files']['prompts.json'] == runs['original']['evidence']['files']['prompts.json']
        print(name, *(round(r[k],3) for k in ('ready','done','steady_tps','batch_tps','request_mib')))
    return runs


def render(runs):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    mpl.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
    ink, muted, blue, teal, amber = '#142C40','#496174','#3869A2','#00776D','#D37922'
    rows = [('original','Original'),('parallel_rank','+ parallel launch'),
            ('indexed','+ indexed weights'),('bound','+ early CUDA'),
            ('device','+ deferred wait'),('ember','Ember / reference')]
    cols = ['run','ready','first','done','steady_tps','batch_tps','request_mib','startup_mib',
            'inflight','steady_tokens','n','first_gpu','all_gpu','pre_engine_s']
    with FIG.with_suffix('.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(cols+['last_bind_start','remaining_to_completion'])
        for item in runs.values():
            w.writerow([item['measurements'][k] for k in cols]+[item.get('last_bind_start'),item.get('remaining')])

    fig = plt.figure(figsize=(13.2,7.75))
    fig.text(.037,.925,'Porting Ember startup optimizations to SGLang + Foundry',
             weight='bold',size=18,color=ink)
    fig.text(.037,.87,'Qwen3-32B BF16   /   4 × H20   /   warm host page cache   /   32 GiB per GPU   /   fresh engine processes',
             color=muted,size=11)
    fig.text(.037,.798,'A   Time to a correct 32-token completion',weight='bold',size=13,color=ink)
    fig.legend(handles=[Patch(color=c,label=l) for c,l in [(blue,'Launch to ready'),(amber,'First request')]],
               loc='center right',bbox_to_anchor=(.935,.804),ncol=2,frameon=False,fontsize=10.5)
    def style(ax, ticks, labels):
        ax.set_yticks(ticks,labels)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='y',colors=ink,length=0,pad=10,labelsize=10.8)
        ax.tick_params(axis='x',colors=muted,length=0,pad=5,labelsize=10)
        ax.grid(axis='x',lw=.6,color='#D4DFE8')
        ax.set_axisbelow(True)
    ax=fig.add_axes([.23,.475,.705,.286])
    ax.set_ylim(len(rows)-.5,-.5)
    ax.set_xlim(0,37)
    style(ax,range(len(rows)),[label for _,label in rows])
    for i,(name,_) in enumerate(rows):
        r=runs[name]['measurements']
        ax.barh(i,r['ready'],color=blue if name!='ember' else teal,height=.59)
        ax.barh(i,r['done']-r['ready'],left=r['ready'],color=amber,height=.59)
        ax.text(r['done']+.36,i,f"{r['done']:.2f} s",color=ink,va='center',weight='bold',size=10.8)
    fig.text(.037,.374,'B   Time after all ranks entered weight binding',weight='bold',size=13,color=ink)
    fig.text(.037,.324,'The same transfer runs on a separate stream in both cases. The scheduler changes when it waits.',
             color=muted,size=10.5)
    sub=fig.add_axes([.23,.102,.705,.196])
    sub.set_ylim(5.5,-.5)
    order = ['indexed','pipeline','pipeline_r','indexed_r','device','bound']
    style(sub,range(6),['Wait in loader','Wait at handover','Handover (repeat)','Loader (repeat)',
                        'Handover, early CUDA','Loader, early CUDA'])
    sub.set_xlim(0,max(runs[n]['remaining'] for n in order)*1.18)
    for i,n in enumerate(order):
        t=runs[n]['remaining']
        sub.barh(i,t,height=.55,color=blue if n.startswith('indexed') or n=='bound' else teal)
        sub.text(t+.085,i,f'{t:.3f} s',va='center',color=ink,size=10.2,weight='bold')
    for y in (1.5,3.5):
        sub.axhline(y,ls='--',lw=.8,color='#A8BAC9')
    fig.text(.037,.024,'Panel A shows cumulative changes. Panel B pairs the two wait points. Both use seconds. '
             'The Ember reference uses its own graph archive.',color=muted,size=9.7)
    for ext in ('.svg','.pdf','.png'):
        fig.savefig(FIG.with_suffix(ext),dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    results = collect()
    RESULT.mkdir(parents=True,exist_ok=True)
    write(RESULT/'analysis.json', results)
    render(results)
