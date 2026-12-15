"""TP4 LOAD ablation. Pair with startup_prime.patch only on an idle worktree."""
import json
import time
from pathlib import Path

ARMS = ('lazy', 'serial', 'private', 'shared', 'full')
RUN = 'startup-prime-20261214'


def bind_prime(graphs, model, cache, stream, workspace, prime):
    import torch
    import foundry
    arm = graphs.study
    assert arm in ARMS
    g = graphs.materialize_seconds
    if arm == 'lazy':
        graphs.prime_eager = None
        return
    private = arm in ('serial', 'private')
    elements = max(128 * model.config.hidden_size, model.lm_head.out_features)
    required = elements * cache.key.element_size()
    assert required <= workspace.nbytes
    g.update(scratch_bytes=required, private_bytes=required if private else 0)

    def prepare():
        with torch.cuda.stream(stream):
            g['prime_begin'] = time.perf_counter()
            offset = foundry.get_current_alloc_offset()
            reserved = torch.cuda.memory_reserved()
            ptr = None
            if private:
                from cuda.bindings import driver as cuda
                from ember.cache.kv_vmm import _CudaArray, checked
                handle = cuda.CUstream(stream.cuda_stream)
                ptr = checked(cuda.cuMemAllocAsync(required, handle))
            try:
                buf = workspace
                if private:
                    buf = torch.as_tensor(_CudaArray(int(ptr), required, stream), device=cache.key.device)
                    assert buf.data_ptr() == int(ptr)
                a, b = buf.data_ptr(), workspace.data_ptr()
                assert (a + required <= b or b + workspace.nbytes <= a) == private
                prime(model, cache, stream, buf)
            finally:
                if ptr is not None:
                    checked(cuda.cuMemFreeAsync(ptr, handle))
            g['prime_end'] = time.perf_counter()
            g['reserved_delta'] = torch.cuda.memory_reserved() - reserved
            g['prime_cursor_delta'] = foundry.get_current_alloc_offset() - offset
            if arm != 'serial' and g['prime_cursor_delta']:
                raise ValueError(('prime moved the capture boundary', arm, g['prime_cursor_delta']))

    graphs.prime_eager = prepare


def probe(p, rank, folder):
    """Only after the last request, profile export and drain. Compare all written KV."""
    import torch
    cache, graphs = p.cache, p.graphs
    v = cache.virtual
    stats = []
    # No live requests. Discard leftover service pages before diagnostic mapping.
    v.update(dict(commit=[], release=sorted(v.mapped - {0})))
    layers, _, heads, width = cache.key.shape
    stride = 2 * layers * heads * width
    assert cache.key.stride(1) == stride
    assert cache.value.data_ptr() == cache.key.data_ptr() + stride // 2 * cache.key.element_size()
    with torch.inference_mode(), torch.cuda.stream(p.stream), p.output_scope():
        with cache.diagnostic_blocks(range(graphs.capture_blocks)):
            for i, entry in enumerate(graphs.entries):
                assert not entry.mixed
                rows, batch = entry.shape
                assert [s for c in entry.chunks for s in c.write_slots] == list(range(rows))
                graphs.plan(entry, entry.chunks, entry.tables)
                inputs = graphs.forward(entry)
                t = inputs[0]
                t.copy_((torch.arange(rows, device=t.device) + 101 * (i + 1)) % 12000)
                # K and V are interleaved by token in this archive. Distinct
                # sentinels catch unwritten entries on either path.
                kv = cache.key.as_strided((rows, stride), (stride, 1))
                kv.fill_(1)
                graphs.replay(entry.attention)
                replay = kv.cpu()
                kv.fill_(-1)
                graphs.model_forward(entry, inputs)
                eager = kv.cpu()
                ok = torch.equal(eager, replay)
                stats.append(dict(name=entry.name, shape=entry.shape, equal=ok,
                                  elements=kv.numel(), changed=0 if ok else int((replay != eager).sum())))
    Path(folder, f'probe-{rank}.json').write_text(json.dumps(stats))


def run():
    import argparse
    import os
    import signal
    from experiments import startup_fairness as bench
    from experiments import startup_counterfactual as control
    from experiments.external_startup import kv

    parser = argparse.ArgumentParser()
    parser.add_argument('claim')
    parser.add_argument('name')
    args = parser.parse_args()
    arm = args.name.split('_')[0]
    assert arm in ARMS
    devices = [int(x) for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',')]
    assert devices in ([0, 1, 2, 3], [4, 5, 6, 7])
    first = 0 if devices[0] == 0 else 90
    assert sorted(os.sched_getaffinity(0)) == list(range(first, first + 90))
    bench.OUT = bench.RUNS / RUN
    bench.OUT.mkdir(exist_ok=True)
    base = bench.prepare

    def prepare(folder, tag, claim):
        cmd, env, arch, files, ref, spec = base(folder, tag, claim)
        kv.GPUS = devices
        receipt = bench.read(folder / 'command.json')
        flags = dict(EMBER_PRIME_ARM=arm, EMBER_PRIME_CHECK=str(folder),
                     CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'])
        receipt['env'].update(flags)
        env.update(flags)
        bench.write(folder / 'command.json', receipt)
        script = Path(__file__).resolve()
        files.extend([script, script.with_suffix('.patch'), Path(control.__file__)])
        assert kv.digest(arch / 'complete.json').startswith('eb71a008f4e4')
        for rank in range(4):
            path = arch / f'rank_{rank}'
            record = bench.read(path / 'ember.json')
            target = control.boundary(path, record['compatibility']['configuration']['base_addr'])
            control.validate_span(record, target)
        return cmd, env, arch, files, ref, spec

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    bench.prepare = prepare
    bench.run(args.name, 'E', args.claim)
    folder = bench.OUT / args.name
    s = bench.read(folder / 'summary.json')
    assert s['groups'] == 449 and not s['preemptions']
    assert not s['mismatches'] and not s['text_misses']
    for rank in bench.read(folder / 'engine.json')['rank_startup']:
        g = rank['graph_materialize']
        assert g['arm'] == arm and ('init_plan_restore' in g) == (arm == 'full')
        assert ('prime_begin' in g) == (arm != 'lazy')
        probe_rows = bench.read(folder / ('probe-%d.json' % rank['rank']))
        assert len(probe_rows) == 22 and all(x['equal'] for x in probe_rows), [x for x in probe_rows if not x['equal']]


if __name__ == '__main__':
    run()
