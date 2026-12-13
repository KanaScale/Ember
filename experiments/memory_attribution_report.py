"""Recompute TP4 memory attribution using only the recorded artifacts on h20."""
import csv
import json
from pathlib import Path

from experiments.memory_attribution import BASE, PROFILE, SAVE, LAYOUTS, MIB, kv, init, read, write, tokens
from experiments.tp_turnover_report import client

OUT = kv.ROOT/'experiments/results'/BASE.name
FIG = kv.ROOT/'docs/figures'
STEM = '2026-12-13-memory-attribution'
FIXED = 165
NAMES = ['budget-attention','budget-full','fixed-full','fixed-attention','fixed-blas','fixed-kv',
         'fixed-full-low','fixed-graphs','fixed-weights','fixed-activations']


def graph_allocations(root):
    amounts = []
    for rank in range(4):
        streams = []
        for kind,n in [('decode',7),('prefill',22)]:
            graphs = list((root/f'rank_{rank}').glob(f'graph_*_{kind}_*.json'))
            assert len(graphs)==n
            events = [e for p in graphs for e in read(p)['allocator_events']['events']]
            assert all(e['type']=='alloc' for e in events)
            assert len({e['ptr'] for e in events})==len(events)
            streams.append(sum(e['size'] for e in events)/MIB)
        amounts.append(streams)
    assert all(row==amounts[0] for row in amounts)
    return amounts[0]


def hashes(p,files):
    return {f:kv.digest(p/f) for f in files}


def common(p,leases):
    meta = read(p/'before.json')
    assert meta==read(p/'after.json') and not read(p/'cleanup.json')['remaining']
    cmd = read(p/'command.json')
    gpu = cmd['env']['CUDA_VISIBLE_DEVICES']
    assert gpu in ('0,1,2,3','4,5,6,7')
    assert cmd['cpu']==list(range(90) if gpu[0]=='0' else range(90,180))
    alloc = read(p/'allocation.json')
    lease, = [a['id'] for a in alloc['my_allocations'] if a['state']=='active' and a['active_gpu_ids']==gpu.split(',')]
    assert leases[lease]['state']=='released' and leases[lease]['gpu_ids']==gpu.split(',')
    files = hashes(p,['before.json','after.json','allocation.json','config.json','command.json',
                      'changes.patch','memory.jsonl','summary.json','cleanup.json','server.log'])
    return dict(gpus=gpu,claim=lease,commit=meta['commit'],files=files)

def measure(name,meta,graphs,ref):
    p = BASE/name
    kind = name.split('-')[1]
    e = read(p/'evidence/final.json')['execution']
    cfg = read(p/'config.json')
    budget = e['memory_budget']
    fixed = name.startswith('fixed')
    groups = budget['kv_group_limit']
    assert groups==(193 if name=='budget-full' else FIXED)
    assert cfg.get('load_kv_groups',0)==(FIXED if fixed else 0)
    assert cfg.get('memory_isolation','')==(kind if kind not in ('weights','full') else '')
    assert cfg['weight_packing']==(kind!='weights')
    assert cfg['load_device_memory_budget_mib']==(40196 if fixed else 23812)
    assert read(p/'cache.json')['all_resident']
    assert tokens(p)==tokens(PROFILE)
    r = client(p)['summary']
    assert r['first_matches'] and r['four_matches']==4 and r['reference_matches']==128
    assert r['steady_tokens']==65536 and r['tokens']==131072
    assert e['scheduling_policy']==ref['scheduling_policy']
    assert len(e['rank_startup'])==len(e['rank_final'])==4
    assert all(not a['cuda_capture_calls'] and a['prefill_graphs']['graphs']==22 for a in e['rank_final'])
    for a in e['rank_startup']:
        opts = a['stages']['optimizations']
        assert opts['shared_scratch']['enabled']==(kind!='attention')
        assert opts['shared_blas']['enabled']==(kind!='blas')
        skip = ('shared_scratch','shared_blas')
        def other(d):
            return {k:v for k,v in d.items() if k not in skip}
        assert other(opts)==other(ref['rank_startup'][0]['stages']['optimizations'])
        assert not a['cuda_capture_calls'] and len(a['graph_materialize']['bucket_restored_seconds'])==7
        assert a['kv_capacity']['reclaimed_bytes']==(0 if kind=='attention' else 896*MIB)
        assert a['kv_residency']['group_bytes']==32*MIB and a['kv_residency']['blocks_per_group']==32
        assert a['activation_arena']['planned_bytes']==(6548 if kind=='activations' else 76)*MIB
        assert a['resource_memory']['attention_workspace_planned_bytes']==dict(attention=1024,blas=160).get(kind,128)*MIB

    # Align NVML to the same client-side measurement interval. The service snapshots
    # below use cudaMemGetInfo; do not subtract them from the NVML readings.
    stream = read(p/'stream.json')
    start, end = min(x['sent'] for x in stream), max(x['done'] for x in stream)
    with (p/'memory.jsonl').open() as f:
        samples = [json.loads(line) for line in f]
    def peak(left,right):
        return max(dev['used_bytes'] for x in samples if left<=x['perf_ns']<=right
                   for dev in x['devices'].values())/MIB
    c64 = peak(start,end)
    assert c64<=(40960 if fixed else 24576)
    memory = read(p/'evidence/residency.json')
    for phase,states in memory.items():
        assert len(states)==4
        for row in states:
            q = row['kv_residency']
            assert q['peak_resident_bytes']==groups*32*MIB
            if phase=='after':
                assert q['resident_bytes']==(groups if kind=='kv' else 1)*32*MIB
    idle = memory['after']
    data = e['rank_startup'][0]
    model, = [x for x in data['resource_memory']['execution']['groups']
              if x['owner']=='model' and x['memory']=='device']
    archive = Path(cfg['archive'])
    if archive.name not in graphs:
        graphs[archive.name] = graph_allocations(archive)
    decode,prefill = graphs[archive.name]
    meta['files'].update(hashes(p,['stream.json','evidence/startup.json','evidence/final.json',
                                  'evidence/residency.json','evidence/tokens.json','versions.json','cache.json']))
    inventory = read(p/'before.json')['archive']
    if kind in LAYOUTS:
        assert inventory==read(BASE/f'save-{kind}/archive.json')
    assert inventory==init.inventory(archive)
    meta['archive'] = str(archive)
    meta['archive_sha256'] = inventory['complete.json']
    return dict(run=name, gpus=meta['gpus'], limit_mib=40960 if fixed else 24576,
                kv_groups=groups, kv_tokens=groups*512-16, kv_peak_mib=groups*32,
                non_kv_mib=max(budget['rank_non_kv_bytes'])/MIB,
                startup_mib=r['startup_mib'], request_mib=c64,
                idle_device_mib=max(x['device_used'] for x in idle)/MIB,
                idle_kv_mib=max(x['kv_residency']['resident_bytes'] for x in idle)/MIB,
                decode_pool_mib=decode,prefill_pool_mib=prefill,
                model_storages=model['storages'],model_mib=model['storage_bytes']/MIB,
                torch_reserved_mib=data['resource_memory']['torch_reserved_bytes']/MIB,
                torch_allocated_mib=data['resource_memory']['torch_allocated_bytes']/MIB,
                worker_scratch_mib=data['resource_memory']['attention_workspace_planned_bytes']/MIB,
                activation_per_stream_mib=data['activation_arena']['planned_bytes']/MIB,
                modal_batch=int(max(e['planned_batch_sizes'],key=e['planned_batch_sizes'].get)),
                preemptions=e['kv_preemptions'], ready_s=r['ready'], ttft_ms=r['ttft_mean_ms'],
                steady_tps=r['steady_tps'], batch_tps=r['batch_tps'], batch_s=(end-start)/1e9,
                inflight=r['mean_concurrency'],steady_s=r['steady_seconds'],
                steady_completions=r['completions_in_window'])


def audit():
    releases = {x['id']:x for p in sorted(BASE.glob('*-release.json')) for x in [read(p)['lease']]}
    assert all(x['state']=='released' for x in releases.values())
    reference = read(kv.RUNS/'backlog-20261213/c64-base-paced/evidence/final.json')['execution']
    runs, evidence, saves, graphs = {}, {}, {}, {}
    for name in NAMES:
        meta = common(BASE/name,releases)
        evidence[name] = meta
        runs[name] = measure(name,meta,graphs,reference)
    for layout in LAYOUTS:
        p = BASE/f'save-{layout}'
        meta = common(p,releases)
        r = read(p/'summary.json')
        assert r['passed'] and r['tokens']==read(SAVE/'summary.json')['tokens']
        assert r['first_tokens']==read(SAVE/'summary.json')['first_tokens']
        meta['files'].update(hashes(p,['cost.json','archive.json']))
        evidence[p.name] = meta
        saves[layout] = read(p/'cost.json')
    assert len({(m['commit'],m['files']['changes.patch']) for m in evidence.values()})==1
    for name,row in runs.items():
        if name.startswith('fixed'):
            baseline = runs['fixed-full-low' if row['gpus'].startswith('0') else 'fixed-full']
            for key in ('non_kv_mib','startup_mib','request_mib','idle_device_mib'):
                row['delta_'+key] = row[key]-baseline[key]
            row['delta_steady_pct'] = 100*(row['steady_tps']/baseline['steady_tps']-1)
    # Check the dirty workspace as well as HEAD; the SAVE and LOAD transfer binaries
    # can be in different installation directories.
    def identity(p):
        before = read(p/'before.json')
        return {k:v for k,v in before['sha256'].items() if '/Ember/ember/' in k or
                '/runtime-v4/' in k or '/Ember/benchmarks/' in k or
                k.endswith(('shards.sha256','ember_blas_workspace.so','memory_attribution.py','external_startup.py'))}
    sources = identity(BASE/'budget-full')
    for name,meta in evidence.items():
        assert sources==identity(BASE/name)
        before = read(BASE/name/'before.json')
        lib = read(BASE/name/'command.json')['env']['EMBER_WEIGHT_TRANSFER_LIBRARY']
        meta['transfer_sha256'] = before['sha256'][lib]
    return dict(records=runs,evidence=evidence,saves=saves,leases=releases,sources=sources)


def plot(rows):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
    ink,grey,teal,blue,amber = '#172D43','#51677B','#087970','#27628D','#BF681C'
    fig = plt.figure(figsize=(13,6.4))
    fig.text(.048,.91,'Where the saved memory goes',size=22,weight='bold',color=ink)
    fig.text(.048,.853,'Qwen3-32B BF16   /   4 × H20   /   128 requests, 2,048 input + 1,024 output tokens each',
             size=11,color=grey)
    fig.text(.048,.753,'A    Fixed KV capacity',size=15,weight='bold',color=ink)
    fig.text(.048,.706,'Request peak saved per GPU (MiB)',size=10.5,color=grey)
    ax = fig.add_axes([.177,.386,.268,.285])
    labels = ['Attention scratch','Graph pools','Packed weights','cuBLAS scratch']
    values = [rows['fixed-'+k]['delta_request_mib'] for k in ('attention','graphs','weights','blas')]
    ax.barh(range(4),values,color=[teal,blue,blue,blue],height=.55)
    ax.set_yticks(range(4),labels,color=ink,fontsize=11)
    ax.set(xticks=[],xlim=(0,1080))
    ax.tick_params(length=0,pad=9)
    ax.spines[:].set_visible(False)
    ax.invert_yaxis()
    for i,v in enumerate(values):
        ax.text(v+25,i,f'{v:,.0f}',va='center',color=ink,weight='bold',size=11)
    act = rows['fixed-activations']['delta_request_mib']
    idle = rows['fixed-kv']['delta_idle_device_mib']
    assert abs(rows['fixed-kv']['delta_request_mib'])<1
    for y,title,detail in [
        (.292,'Activation reuse', f'{act:,.0f} MiB vs. per-layer private outputs (upper bound)'),
        (.166,'On-demand KV', f'{idle:,.0f} MiB after trim, no reduction at full occupancy')]:
        fig.text(.048,y,title,color=ink,weight='bold',size=11)
        fig.text(.048,y-.044,detail,color=grey,size=10)
    x=.515
    fig.text(x,.753,'B    Fixed 24 GiB budget per GPU',size=15,weight='bold',color=ink)
    fig.text(x,.706,'Only attention scratch sharing changes',size=10.5,color=grey)
    a,b=rows['budget-attention'],rows['budget-full']
    columns = [x,.761,.862,.961]
    def line(y,vals,header=False):
        for i,(left,val) in enumerate(zip(columns,vals)):
            fig.text(left,y,val,ha='right' if i else 'left',va='center',
                     size=10 if header else 11,weight='bold' if i==3 and not header else 'normal',
                     color=grey if header else (teal if i==3 else ink))
    line(.628,('Metric','Private','Shared','Change'),True)
    specs = [('Request peak (MiB)','request_mib'),('KV (MiB)','kv_peak_mib'),
             ('KV token slots','kv_tokens'),('Modal batch','modal_batch'),
             ('Steady token/s','steady_tps'),('Batch token/s','batch_tps')]
    for i,(label,key) in enumerate(specs):
        y=.555-.072*i
        delta=b[key]-a[key]
        change=f'{100*delta/a[key]:+.1f}%' if key.endswith('tps') else f'{delta:+,.0f}'
        if abs(delta)<.5:
            change='≈ 0'
        fig.add_artist(plt.Line2D([x,.961],[y+.036]*2,color='#D6E3E8',lw=.8))
        line(y,(label,f'{a[key]:,.0f}',f'{b[key]:,.0f}',change))
    fig.text(.048,.046,'Each contrast changes one mechanism. Individual effects may overlap. '
             'Steady throughput uses the middle 65,536 output tokens.',size=10,color=grey)
    for fmt in ('png','svg','pdf'):
        fig.savefig(FIG/f'{STEM}.{fmt}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    data = audit()
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/'analysis.json',data)
    rows = data['records']
    with (FIG/f'{STEM}.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows['fixed-full']))
        writer.writeheader()
        writer.writerows(rows.values())
    plot(rows)
