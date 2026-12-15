"""Run on h20. Compare a synthetic four-process transport reference to full LOAD."""
from experiments.startup_floor import ARCH, OUT, SOURCE, RESULT, GPUS, ROOT, read, write, now
import sys
from hashlib import sha256


def alias_control():
    """CPU counterfactual. Keep every validation but hand _ordered roots first."""
    from ember.resources import resource_plan as plan
    from ember.resources.resource_schema import ResourceSpec, Requirement, OperationSpec, StorageSpec
    data = read(ARCH/'rank_0/ember.json')['execution_resources']['plan']
    specs = [ResourceSpec(**{**s,'storage':StorageSpec(**s['storage']) if s['storage'] else None})
             for s in data['resources']]
    ops = [OperationSpec(o['id'],after=tuple(o['after']),requires=tuple(Requirement(**r) for r in o['requires']))
           for o in data['operations']]
    old = plan._ordered
    records = []
    for group in (False,True):
        marks = []
        def order(values):
            begin = now()
            if group:
                # Stable initial partition for this two-level plan. Validation
                # and alias traversal still use the production implementation.
                values = sorted(values,key=lambda s:s.alias_of is not None)
            result = old(values)
            marks.append(now()-begin)
            return result
        plan._ordered = order
        try:
            begin = now()
            derived = plan.compile_plan(specs,ops)
            elapsed = now()-begin
        finally:
            plan._ordered = old
        assert derived.description()==data and len(marks)==1
        records.append(dict(root_first=group, compile_s=elapsed, order_s=marks[0]))
    return records

def service(name):
    p=SOURCE/name
    data=read(p/'engine.json')
    scores=read(p/'summary.json')
    setup=read(p/'command.json')
    start=read(p/'clock.json')['start']/1e9
    assert read(p/'before.json')==read(p/'after.json')
    assert setup['env']['CUDA_VISIBLE_DEVICES']=='0,1,2,3'
    assert not scores['mismatches'] and not scores['text_misses'] and scores['groups']==449
    assert not scores['preemptions'] and scores['steady_tokens']==65536
    ranks=[]
    for entry in data['rank_startup']:
        s, g = entry['stages'],entry['graph_materialize']
        assert g['arm']=='full' and 'init_plan_restore' in g
        pipeline=s['weight_pipeline']
        assert pipeline['bytes']==16382076928 and pipeline['chunks']==717
        origin=s['graphs_ready_monotonic']-s['graphs_ready']-start
        marks = {k:origin+s[k] for k in ('device_ready','process_group_ready','foundry_ready',
                 'model_created','model_storage_and_kv_ready','communication_ready','graph_manager_ready',
                 'prefill_graphs_ready','before_materialize','graphs_ready')}
        marks.update(reader=pipeline['reader_start_monotonic']-start,
                     weights=pipeline['data_ready_monotonic']-start,
                     submit=g['restore_submit_monotonic']-start,
                     handover=g['restore_handover_monotonic']-start,
                     prime_start=g['prime_begin']-start,prime_end=g['prime_end']-start)
        sub=dict(runtime=s['runtime'],model=s['model_build_breakdown'],decode_comm=s['collective_prepare'],
                 prefill_comm=s['prefill_collective_prepare'],reduce_norm=s['reduce_norm'],
                 graph=g['graph_build'],prime=g['prime_eager'],metadata=g['metadata_read'],
                 replay_only=g['init_plan_restore']-g['metadata_read'],execution_bind=g['execution_bind'],
                 reset=g['runtime_state_reset'],early_cuda=s['early_cuda_init'],wait_cuda=s['early_cuda_wait'],
                 aot_imports=s['aot_host_imports'],host_fill=pipeline['host_prepare_seconds'],
                 native_bind=pipeline['native_bind_seconds'],load=pipeline['total_seconds'])
        ranks.append(dict(rank=entry['rank'],times=marks,parts=sub))
    t={k:max(a['times'][k] for a in ranks) for k in ranks[0]['times']}
    t.update({k:scores[k] for k in ['ready','first','done']})
    metrics=dict(driver_to_reader=t['reader']-t['device_ready'],handover_lag=t['handover']-t['weights'],
                 commit=t['ready']-t['handover'],ready_lag=t['ready']-t['weights'],
                 first_request=t['done']-t['ready'],decode_remaining=t['done']-t['first'],
                 steady_tps=scores['steady_tps'],inflight=scores['inflight'],request_mib=scores['request_mib'],
                 graph_only_limit=t['done']-(t['handover']-t['weights']),
                 weight_gate_limit=t['weights']+t['done']-t['ready'])
    return dict(times=t,metrics=metrics,ranks=ranks,coordinator=data['startup_stages'],
                engine_sha256=sha256((p/'engine.json').read_bytes()).hexdigest())


def calibration(name):
    p=OUT/name
    assert read(p/'before.json')==read(p/'after.json')
    assert not read(p/'cleanup.json')['remaining']
    cfg=read(p/'setup.json')
    lease=read(OUT/('release-'+cfg['lease']+'.json'))['lease']
    assert lease['state']=='released'
    run=read(p/'reference.json')
    assert sorted(a['rank'] for a in run['ranks'])==GPUS
    assert all(a['bytes']==16382076928 and a['chunks']==717 and a['checked']==718 for a in run['ranks'])
    ts=[a['times'] for a in run['ranks']]
    context=max(x['current'] for x in ts)-run['start']
    end=max(x['copy_end'] for x in ts)-run['start']
    elapsed=max(x['copy_end'] for x in ts)-min(x['copy_begin'] for x in ts)
    n=run['ranks'][0]['bytes']
    return dict(process_to_context=context,staging=end-elapsed-context,copy=elapsed,
                process_to_copy_end=end,GBps_per_gpu=n/elapsed/1e9,link_min=n/(32e9*16*128/130/8),
                setup=cfg,lease=lease,raw=run)


def draw(results):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(12.0,5.60))
    ink='#192F43'
    gray='#536579'
    blue,amber,teal,purple='#446D96','#E49937','#048276','#765294'
    fig.text(.042,.91,'What sets the startup time of a fresh Ember process?',size=18,weight='bold',color=ink)
    fig.text(.042,.85,'Qwen3-32B  /  TP4 on H20  /  warm weight files  /  first correct 32-token result',size=11,color=gray)
    ax=fig.add_axes([.244,.245,.707,.53])
    ax.set(xlim=(0,5.96),ylim=(-.52,5.53))
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#E3E9F0')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,labelsize=10,colors=gray,pad=7)
    ax.set_yticks([])
    ax.set_xticks(list(range(6)),[f'{t} s' for t in range(6)])
    def lane(y,title):
        ax.text(-.16,y,title,weight='bold',color=ink,size=10,ha='right',va='center')
    def bar(y,left,right,color,label):
        ax.barh(y,right-left,left=left,height=.59,color=color)
        if label:
            ax.text((left+right)/2,y,label,weight='bold',color='white',size=9,ha='center',va='center')
    def stamp(y,v):
        ax.text(v+.065,y,f'{v:.3f} s',size=9.8,weight='bold',color=ink,va='center')
    t=results['full']['times']
    lane(5,'Device setup')
    bar(5,0,t['device_ready'],blue,'Launch, imports and CUDA')
    stamp(5,t['device_ready'])
    lane(4,'Weight pipeline')
    bar(4,t['reader'],t['weights'],amber,'Read and copy')
    stamp(4,t['weights'])
    lane(3,'Execution setup')
    bar(3,t['device_ready'],t['submit'],teal,'Prepare and bind')
    bar(3,t['submit'],t['handover'],purple,'')
    stamp(3,t['handover'])
    lane(2,'First request')
    bar(2,t['ready'],t['done'],ink,'')
    stamp(2,t['done'])
    ax.plot([t['weights']]*2,[2.54,4.46],ls='--',lw=1.3,color='#A55300')
    ax.axhline(1.34,color='#BBCCDE',lw=.9)
    c=results['calibration']
    lane(.54,'Driver + pinned copy')
    bar(.54,0,c['process_to_context'],blue,'Minimal processes and CUDA')
    bar(.54,c['process_to_copy_end']-c['copy'],c['process_to_copy_end'],amber,'')
    stamp(.54,c['process_to_copy_end'])
    fig.text(.042,.10,'Full LOAD, run 1. Markers use the last rank at each milestone. Purple covers graph submission through handover.',
             color=gray,size=9.8)
    fig.text(.042,.049,'The separate calibration copies the same bytes from prefilled host buffers. It runs no model and serves no requests.',
             color=gray,size=9.8)
    for ext in ('png','svg','pdf'):
        fig.savefig(ROOT/f'docs/figures/2026-12-14-startup-floor.{ext}',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='alias':
        write(OUT/'alias.json',alias_control())
    else:
        result={n:service(n) for n in ('full','full_r')}
        c=calibration('driver')
        result.update(calibration=c,cpu=read(OUT/'cpu.json'),alias=read(OUT/'alias.json'))
        for name in ['full','full_r']:
            run=result[name]
            t=run['times']
            m=run['metrics']
            m['pinned_reference_plus_request']=c['process_to_copy_end']+m['first_request']
            gap=[t['device_ready']-c['process_to_context'],m['driver_to_reader']-c['staging'],
                 t['weights']-t['reader']-c['copy'],m['ready_lag']]
            assert abs(sum(gap)-(t['done']-m['pinned_reference_plus_request']))<1e-6
            m['gap_accounting_s']=gap
            print(name,{k:round(v,4) for k,v in t.items()},m)
        RESULT.mkdir(parents=True,exist_ok=True)
        write(RESULT/'analysis.json',result)
        draw(result)
