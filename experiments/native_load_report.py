"""Rebuild native LOAD measurements from raw h20 logs and matched receipts."""
import json
import sys
from experiments import startup_fairness_report as audit
from experiments.startup_fairness import ROOT, read, write, digest
from experiments.native_load import OUT, LIB, MODES, validate

RESULT = ROOT/'experiments/results'/OUT.name


def inspect(name):
    p = OUT/name
    validate(p)
    r, stages, evidence = audit.score(p)
    r['run'] = name
    env = read(p/'command.json')
    assert env['env'].pop('EMBER_WEIGHT_RESTORE') == MODES[name[0]]
    assert env['env']['EMBER_WEIGHT_TRANSFER_LIBRARY'] == str(LIB)
    assert stages['policy']['mixed_forward'] and stages['policy']['streaming_ttft_ms'] == 2000
    engine = read(p/'engine.json')
    ranks = []
    base = read(p/'clock.json')['start']/1e9
    for item, final in zip(engine['rank_startup'], engine['rank_final'], strict=True):
        s, g = item['stages'], item['graph_materialize']
        w = s['weight_pipeline']
        assert s['startup_plan'] == stages['worker_plan']
        assert all(s['startup_plan'][k] for k in ('transfer','read_files','early_backend','prime_prefill','overlap_comm'))
        assert all(s['startup_plan']['artifacts'][k] for k in ('weight_index','prefill_init','prefill_aot','flashinfer_aot'))
        t = {k[:-10]: v-base for row in (s, w, g, w['bind_stages']) for k,v in row.items()
             if k.endswith('_monotonic')}
        t.update(rank=item['rank'], cursors=s['weight_cursors'], mixed=final['mixed_forward_batches'],
                 host=s.get('weight_host_prepare',0), cuda_wait=s['early_cuda_wait'],
                 cuda_init=s['early_cuda_init'], bind=w['native_bind_seconds'], fill=w['host_prepare_seconds'],
                 build=g['graph_build'], prime=g['prime_eager'], handover_wait=g['graph_finish_wait_and_handover'],
                 exec_bind=g['execution_bind'], gc=s.get('weight_gc'), model_gc=s.get('model_full_collections'))
        t['lead_ms'] = 1000*(t['weight_views_end']-t['first_h2d'])
        t['root_to_first_h2d_ms'] = 1000*(t['first_h2d']-t['weight_root'])
        assert t['mixed'] > 0
        ranks.append(t)
    for k in ('device','archive_verified','files_ready','weight_root','weight_views_begin',
              'weight_views_end','first_h2d','dma_done','data_ready','communication','restore_submit',
              'prime_done','restore_handover','graphs_ready','bind','host','exec_bind','fill','build','prime'):
        r[k] = max(t[k] for t in ranks)
    r['lead_ms'] = [min(t['lead_ms'] for t in ranks),max(t['lead_ms'] for t in ranks)]
    r['root_to_first_h2d_ms'] = [t['root_to_first_h2d_ms'] for t in ranks]
    r['post_device'] = r['done']-r['device']
    r['graph_tail'] = r['restore_handover'] - r['data_ready']
    r['h2d_from_device'] = r['first_h2d'] - r['device']
    r['handover_from_device'] = r['restore_handover'] - r['device']
    r['ttft'] = r['first'] - r['ready']
    ident = read(p/'before.json')
    files = {k:v for k,v in ident['sha256'].items() if not k.startswith(str(OUT/name)+'/')}
    control = dict(commit=ident['commit'], status=ident['status'], diff=evidence['files']['changes.patch'],
                   archive=evidence['archive_digest'], prompts=evidence['files']['prompts.json'],
                   versions=evidence['files']['versions.json'], env=env['env'], cpu=env['cpu'],
                   config=read(p/'config.json'), policy=stages['policy'], startup=stages['worker_plan'],
                   workload=[{k:f[k] for k in ('graph_replay_buckets','mixed_forward_batches',
                                               'mixed_forward_decode_rows','prefill_tokens')}
                             for f in engine['rank_final']],
                   cursors=[t['cursors'] for t in ranks], files=files)
    return dict(summary=r,ranks=ranks,evidence=evidence), control


if __name__ == '__main__':
    result, reference = {}, None
    for name in sys.argv[1:] or ['A','B','C','D','D_r','C_r','B_r','A_r']:
        result[name], control = inspect(name)
        if reference is None:
            reference = control
        assert reference == control, [k for k in control if reference[k] != control[k]]
        r = result[name]['summary']
        print(name, ' '.join(f'{k}={r[k]:.5f}' for k in ('device','first_h2d','data_ready','restore_submit',
              'restore_handover','ready','first','done','steady_tps','post_device','request_mib')))
    RESULT.mkdir(exist_ok=True, parents=True)
    raw = reference.pop('files')
    reference['code_digest'] = digest(json.dumps(raw,sort_keys=True))
    reference['files'] = {k:v for k,v in raw.items() if k.startswith(str(ROOT/'ember')+'/')
                          or k.endswith(('transfer.cpp','transfer.so','libcuda_hook.so',
                                         'libfoundry_ops.so','experiments/native_load.py'))}
    comparisons = {}
    for old, new in ('AB','BC','CD','AD'):
        pairs = []
        for suffix in ('','_r'):
            if old+suffix not in result or new+suffix not in result:
                continue
            a, b = [result[n+suffix]['summary'] for n in (old,new)]
            change = {k+'_saved_ms': 1000*(a[k]-b[k]) for k in
                      ('device','first_h2d','data_ready','restore_submit','restore_handover',
                       'post_device','ready','first','done')}
            change.update(steady_pct=100*(b['steady_tps']/a['steady_tps']-1),
                          faster_pct=100*(1-b['done']/a['done']))
            pairs.append(change)
        comparisons[old+new] = pairs
    write(RESULT/'analysis.json',dict(controls=reference, runs=result, paired=comparisons))
    for name, pairs in comparisons.items():
        print(name,[(round(r['done_saved_ms'],2),round(r['steady_pct'],3)) for r in pairs])
