"""Recheck native bootstrap from the same H20 archive and server-side LOAD clocks."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from experiments.native_bootstrap import OUT, SAVE
from experiments.resident_runtime import check_cycle
from experiments.resident_runtime_report import checksum, match, measure, verify_run
from experiments.startup_fairness import ROOT, TP4, read

RESULT = ROOT/'experiments/results'/OUT.name/'analysis.json'


def timing(d, samples, prompts, refs, native):
    rec = measure(d, samples, prompts, refs)
    e, marks = read(d/'engine.json'), read(d/'marks.json')
    mode = e['startup_stages'].get('resident', 'cold')
    start = (read(d/'clock.json')['start'] if mode == 'cold' else marks['entry']) / 1e9
    stages = [r['stages'] for r in e['rank_startup']]
    pipes = [s['weight_pipeline'] for s in stages]
    graphs = [r['graph_materialize'] for r in e['rank_startup']]
    assigned = [r['host_cpu'] for r in e['rank_startup']]
    assert rec['inflight'] > 63.9 and rec['groups'] == 449
    assert all(bool(w.get('native_bootstrap')) == native for w in pipes)
    assert all(not w['host_staging_live_bytes'] for w in pipes)
    if native:
        assert all(w['before_torch'] == (mode=='cold') and w['reader_threads']==8
                   and w['reader_start_monotonic'] <= w['mapped_monotonic'] <= w['first_h2d_monotonic']
                   <= w['dma_done_monotonic'] <= w['data_ready_monotonic'] <= s['graphs_ready_monotonic']
                   for w,s in zip(pipes,stages,strict=True))
    timeline = {}
    for rows, names in ((pipes, ['reader_start','map_begin','mapped','admit','adopt','read_dispatch',
                                 'first_h2d','dma_done','data_ready']),
                        (stages, ['primary_started','primary_ready','device','weight_root','communication',
                                  'prefill_bound','graphs_ready']),
                        (graphs, ['restore_submit','prime_done','restore_handover'])):
        for key in names:
            if key+'_monotonic' in rows[0]:
                timeline[key] = [x[key+'_monotonic']-start for x in rows]
    def ms(rows, key):
        return [round(1000*r.get(key,0),3) for r in rows]
    rec.update(mode=mode, cpus=assigned, native=native, launch=e['startup_stages'],
               timeline=timeline, bind_ms=ms(graphs,'execution_bind'), gc_ms=ms(graphs,'bind_gc_seconds'),
               full_collections=[g.get('bind_full_gc',0) for g in graphs],
               backend_ms=ms(stages,'backend_imports'), host_ms=ms(pipes,'host_prepare_seconds'),
               submit_ms=ms(pipes,'copy_submit_seconds'), wait_ms=ms(pipes,'copy_wait_seconds'))
    if mode=='warm':
        rec['preparation_gc_ms'] = ms(read(d/'warm.json')['ranks'],'import_gc')
    return rec


def report(extra):
    archive = read(SAVE/'S3/after.json')['archive']
    truth = read(SAVE/'S3/summary.json')['graph_checks']
    refs = {r['prompt_sha256']:r for r in read(TP4/'evidence/tokens.json')}
    prompts = read(OUT/'I_cold/prompts.json')
    config = read(OUT/'I_cold/config.json')
    identities, results, comparisons, probes, flags, binaries = {}, {}, {}, {}, {}, {}
    for rev in ('','2'):
        controls = ['cold'+rev,'cycle'+rev]
        if rev:
            controls.extend(extra)
        stamp = options = None
        for probe in ['N_cold_probe'+rev, 'N_probe'+rev]:
            d = OUT/probe
            identities[probe], sources = verify_run(d, archive)
            if stamp is None:
                stamp = sources
            assert sources == stamp
            is_cold = 'cold' in probe
            if not is_cold:
                check_cycle(d,probe=True)
            checks = []
            for i in ([1] if is_cold else [1,2]):
                report = read(d/('probe.json' if is_cold else f'checks{i}.json'))
                assert report['graphs'] == truth
                match(report['replies'],prompts[:5],refs)
                kv = [read(d/f'probe-{r}.json') for r in range(4)] if is_cold else report['kv']
                assert len(kv)==4 and all(len(k)==22 and all(v['equal'] for v in k) for k in kv)
                checks.append(dict(decode=sum(len(r['graphs']) for r in truth),kv=sum(map(len,kv)),replies=5))
            probes[probe] = checks
        for case in controls:
            for prefix in ('I_', 'N_'):
                n = prefix + case
                d = OUT/n
                identities[n], sources = verify_run(d,archive)
                assert sources == stamp
                cmd = read(d/'command.json')
                env = cmd['env'].copy()
                assert env.pop('EMBER_NATIVE_LOAD') == str(int(prefix=='N_'))
                if options is None:
                    options = env
                assert env == options and cmd['cpu']==list(range(90,180))
                assert config==read(d/'config.json') and identities[n]['cache']['all_resident']
                samples = [json.loads(line) for line in (d/'memory.jsonl').read_bytes().splitlines()]
                assert all(len({pid for row in samples for pid in row['devices'][g]['compute_pids']})==1
                           for g in ('4','5','6','7'))
                if 'cycle' in n:
                    check_cycle(d)
                for suffix in (['','/resume'] if 'cycle' in n else ['']):
                    target = OUT/(n+suffix)
                    assert read(target/'config.json') == config
                    results[n+suffix] = timing(target,samples,prompts,refs,prefix=='N_')
            for suffix in (['','/resume'] if 'cycle' in case else ['']):
                n = case+suffix
                a,b = results['I_'+n],results['N_'+n]
                for k in ('work','groups','steady_tokens','active_optimizations','cpus','mode'):
                    assert a[k] == b[k],(n,k)
                gains = {k:round(1000*(a[k]-b[k]),3) for k in
                         ('ready','first','done','first_h2d','weight_ready','graph_ready')}
                comparisons[n] = dict(gain_ms=gains, done_pct=100*(1-b['done']/a['done']),
                                      steady_pct=100*(b['steady_tps']/a['steady_tps']-1))
        flags[rev or '1'] = options
        binaries[rev or '1'] = {k:v for k,v in stamp.items() if k.endswith('.so')}
    for path,h in stamp.items():
        assert sha256(Path(path).read_bytes()).hexdigest() == h, path
    data = dict(archive_digest=checksum(archive), complete=archive['complete.json'], identity=identities,
                config=config, flags=flags, binaries=binaries, probes=probes, measurements=results,
                active=read(OUT/'N_cold2/engine.json')['rank_startup'][0]['stages']['optimizations'],
                comparisons=comparisons)
    RESULT.parent.mkdir(exist_ok=True, parents=True)
    RESULT.write_text(json.dumps(data,indent=2)+'\n')
    print(sha256(RESULT.read_bytes()).hexdigest(),RESULT)
    for n,x in comparisons.items():
        print(n,x)


if __name__ == '__main__':
    report(sys.argv[1:])
