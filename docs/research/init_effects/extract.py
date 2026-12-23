"""Extract an anonymized CPU fixture from the existing h20 LOAD records. Run from repo root."""
from hashlib import sha256
import json
from pathlib import Path

BASE = Path('experiments/runs')
ARCHIVE = BASE / 'service-20261217/archive-p17a'
TIMELINE = BASE / 'timeline-20261223'
RUNS = ('E', 'E2', 'cause/Ecold', 'cause/Ewarm', 'cause/weights/Efresh', 'cause/weights/Ereuse')
COMMIT = '0d2268b5a0ff69488741e549af90795cd591f1d8'


def check(condition, clue):
    if not condition:
        raise ValueError(f'unqualified history: {clue}')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def archive_meta():
    group = read(ARCHIVE / 'complete.json')
    cfg = group['identity']['configuration']
    comm = group['execution_plan']['payload']['group']['communication']
    check(comm['pack_gather'] and not comm['push_reduce'] and comm['algorithm'] == 'multimem', 'comm')
    check(cfg['world_size'] == 4 and cfg['decode_reduce_norm'] and cfg['elastic_kv'], 'layout')
    metas = []
    for rank in range(4):
        folder = ARCHIVE / f'rank_{rank}'
        image = read(folder / 'execution-image.json')
        check(image['manifest'] == digest(folder / 'ember.json') and image['rank'] == rank, 'manifest')
        record = read(folder / 'ember.json')
        init = record['restore_init_plan']
        memory = init['memory']
        contract = init['contract']
        check((contract['backend'], contract['revision']) == ('bf16-paged-tp', 2), 'backend')
        check(contract['resources'][-1]['policy'] == 'zero-kv-and-collective', 'reset policy')
        cursor = cfg['base_addr'] + memory['start_offset']
        for op in memory['events']['events']:
            check(op['type'] == 'alloc' and op['ptr'] == cursor, 'non-contiguous / unmodelled event')
            cursor += op['size']
        first = read(folder / 'graph_0_decode_1.json')['allocator_events']['start_base_addr']
        check(first == cursor == cfg['base_addr'] + memory['end_offset'], 'first graph')
        resources = record['execution_resources']
        slots = {s['id']: s['storage'] for s in resources['plan']['resources']}
        root = 'storage:tp:buffer'
        layout = image['startup']['decode']
        check(layout['routes']['packed'] and not slots[root]['alias_of'], 'packed storage')
        total = slots[root]['nbytes']
        views = {root: [root, 0, total]}
        for name in ('tp:buffer', 'tp:gather'):
            s = slots[name]
            start, size = s['alias_offset'], s['nbytes']
            check(s['alias_of'] == root and 0 <= start < start + size <= total, name)
            check(layout['pointers'][name] == layout['pointers']['tp:buffer'] + start, name)
            views[name] = [root, start, size]
        kv = resources['contracts']['kv_residency']
        check(kv['zero_groups'] == [0] and kv['pinned_groups'] == [0], 'padding')
        views['kv:padding'] = ['group0', 0, kv['group_bytes']]
        rn = resources['contracts']['decode_reduce_norm']
        check(rn['state'] == 'fresh-peer-bindings-and-reset-lamport', 'protocol')
        metas.append(dict(views=views, cursor=cursor, first_graph=first,
                          allocator_bytes=[op['size'] for op in memory['events']['events']],
                          worker_prepare=cfg['worker_prepare_overlap'], protocol_sha256=rn['source_sha256']))
    check(all(m == metas[0] for m in metas), 'different rank projections')
    return metas[0]


def collect():
    meta = archive_meta()
    runs = {}
    identity = None
    for name in RUNS:
        d = TIMELINE / name
        before = read(d / 'before.json')
        check(before == read(d / 'after.json'), name + ' changed')
        check(before['commit'] == COMMIT and not before['status'] and not before['diff'], name)
        cfg = read(d / 'config.json')
        check(cfg['mode'] == 'load' and Path(cfg['archive']).resolve() == ARCHIVE.resolve(), name)
        check(cfg['worker_prepare_overlap'] == meta['worker_prepare'] and cfg['decode_reduce_norm'], name)
        hashes = before['sha256']
        code = {k.split('/Ember/ember/')[-1]: h for k, h in hashes.items() if '/Ember/ember/' in k}
        runtime = next(h for k, h in hashes.items() if k.endswith('/libfoundry_ops.so'))
        # The weight page-cache experiment deliberately used a separate file set.
        model = Path(cfg.pop('model'))
        check(model.name == 'Qwen3-32B', name + ' model')
        sizes = {k: v[0] for k, v in before['shards'].items()}
        check(len(sizes) == 17, name + ' file inventory')
        current = (before['archive'], code, runtime, cfg, sizes)
        if identity is None:
            identity = current
            prefix = Path(read(d / 'command.json')['argv'][0]).parents[1]
            protocol = next(prefix.glob('lib/python*/site-packages/flashinfer/comm/trtllm_mnnvl_ar.py'))
            check(digest(protocol) == meta['protocol_sha256'], 'protocol backend')
            for f, h in before['archive'].items():
                check(digest(ARCHIVE / f) == h, f)
            check('distributed/worker_runtime.py' in code, 'source stamp')
            for f, h in code.items():
                check(digest(Path('ember') / f) == h, f)
        check(current == identity, name + ' provenance')
        stats = read(d / 'engine.json')
        summary = read(d / 'summary.json')
        check(not summary['token_misses'] and not summary['text_misses'], name + ' output')
        rows = []
        for rank, r in enumerate(stats['rank_startup']):
            s, g = r['stages'], r['graph_materialize']
            check(r['rank'] == rank and r['cuda_capture_calls'] == 0, 'capture')
            check(s['image_startup']['communication'] and s['image_startup']['operators'], 'image')
            check(s['startup_plan']['artifacts']['prefill_init'] and s['image_kernels'] == 4, 'bind')
            check(s['collective_prepare']['warmup'] == s['prefill_warmup_forward_calls']
                  == g['warmup_forward_calls'] == 0, 'real warmup')
            check(r['budget_snapshot']['kv_resident_bytes'] == meta['views']['kv:padding'][2], 'KV')
            check(s['weight_pipeline']['native_bootstrap'] and s['prefill_plan_bind'] > 0, 'cold LOAD')
            rows.append(dict(reset=g['runtime_state_reset'], handover=g['restore_handover_monotonic'],
                             data_ready=s['weight_pipeline']['data_ready_monotonic'],
                             prime=g['prime_eager'], prime_done=g['prime_done_monotonic'],
                             post_norm=s['prefill_aot'], bind=s['prefill_plan_bind']))
        check(len(rows) == 4, 'incomplete group')
        runs[name] = dict(separate_files='weights/' in name, ranks=rows, ready=summary['ready'], engine_sha256=digest(d / 'engine.json'))
    return dict(commit=COMMIT, archive=identity[0]['complete.json'], runtime=identity[2], meta=meta, runs=runs)


if __name__ == '__main__':
    print(json.dumps(collect(), indent=2))
