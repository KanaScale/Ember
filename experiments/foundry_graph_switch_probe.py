"""Bounded single-GPU probe of native/default LOAD/shared-exec bucket switches.

Synthetic kernels only. Timings are on the server, synchronized per replay;
they are not model latency or pure device execution time.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import time

from ember.persistence import ensure_foundry_hook, prepare_foundry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('native', 'save', 'load'), required=True)
    p.add_argument('--exec-share', choices=('0', '1'), default='0')
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--claim-id', required=True)
    p.add_argument('--gpu', required=True)
    a = p.parse_args()
    if a.output.exists() or (a.phase == 'save' and a.archive.exists()):
        p.error('output/SAVE archive must be new')
    os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
    os.environ['FOUNDRY_ENABLE_EXEC_SHARE'] = a.exec_share
    if os.environ.get('EMBER_FOUNDRY_REEXEC') != '1':
        from experiments.run_sglang_custom_ar_screen import allocation
        allocation(a.claim_id, [a.gpu], 'claim')
    ensure_foundry_hook(a.phase, 'experiments.foundry_graph_switch_probe')
    import torch
    import foundry
    source = hashlib.sha256(Path(inspect.getfile(foundry.CUDAGraph)).read_bytes()).hexdigest()
    if source != '8d63b68d2b6ea5fc42c558116205648d80a548e7530304b353da3832373afd20':
        raise ValueError('this probe is qualified only for Foundry 8ebf121')
    saved = None
    if a.phase == 'load':
        saved = json.loads((a.archive / 'switch.json').read_text())
        if saved['source_sha256'] != source:
            raise ValueError('archive source differs')
    prepare_foundry(a.phase, str(a.archive), 0x600000000000, '1GB',
                    require_ember_archive=False)
    stream = torch.cuda.Stream()
    foundry.graph.default_capture_stream = stream
    xs = [torch.ones(n, device='cuda') for n in (16384, 32768)]
    ys = [torch.empty_like(x) for x in xs]
    pointers = [[x.data_ptr(), y.data_ptr()] for x, y in zip(xs, ys)]

    def body(i):
        ys[i].copy_(xs[i])
        for _ in range(128):
            torch.add(ys[i], i + 1, out=ys[i])

    with torch.cuda.stream(stream):
        for i in range(2):
            body(i)
    torch.cuda.synchronize()
    paths = [str(a.archive / f'graph_{i}_decode_{i+1}.json') for i in range(2)]
    graphs = []
    started = time.perf_counter()
    if a.phase in ('native', 'save'):
        if a.phase == 'save':
            a.archive.mkdir(parents=True)
        for i in range(2):
            graph = torch.cuda.CUDAGraph() if a.phase == 'native' else foundry.CUDAGraph()
            with (torch.cuda.graph(graph, stream=stream) if a.phase == 'native' else foundry.graph(graph)):
                body(i)
            if a.phase == 'save':
                graph.save(paths[i], ys[i])
            graphs.append(graph)
        if a.phase == 'save':
            foundry.save_graph_manifest(str(a.archive), enable_templates=True)
            foundry.ops.pack_fatbins_to_folder(str(a.archive))
            foundry.ops.set_pack_fatbins_on_exit(False)
            (a.archive / 'switch.json').write_text(json.dumps(dict(
                source_sha256=source, pointers=pointers), indent=2) + '\n')
    else:
        if saved['pointers'] != pointers:
            raise ValueError('LOAD pointers differ')
        pending = foundry.CUDAGraph.start_graph_builds(paths)
        for i in range(2):
            graph, output = foundry.CUDAGraph.finish_one_graph_load(pending, i)
            if output.data_ptr() != ys[i].data_ptr():
                raise ValueError('restored output binding differs')
            graphs.append(graph)
    torch.cuda.synchronize()
    prepare_seconds = time.perf_counter() - started
    if a.phase != 'native':
        foundry.stop_allocation_region()
    rows, last, valid = [], None, True
    # Repeated and alternating steps are paired within each round. Changing
    # the inputs catches stale member bindings. Validation is outside timing.
    for iteration in range(7):
        for i in (0, 0, 1, 1, 0, 0, 1, 1):
            xs[i].fill_(iteration + 1)
            torch.cuda.synchronize()
            start = time.perf_counter()
            graphs[i].replay()
            launch = time.perf_counter()
            torch.cuda.synchronize()
            done = time.perf_counter()
            output = ys[i].cpu().numpy()
            expected = iteration + 1 + 128 * (i + 1)
            correct = bool((output == expected).all())
            valid &= correct
            rows.append(dict(round=iteration, warmup=iteration == 0, bucket=i + 1,
                switched=last is not None and last != i, launch_us=(launch-start)*1e6,
                synchronized_step_us=(done-start)*1e6, output_equal=correct,
                expected_value=expected, elements=output.size,
                output_sha256=hashlib.sha256(output.tobytes()).hexdigest()))
            last = i
    summary = {}
    for switched in (False, True):
        group = [r for r in rows if not r['warmup'] and r['switched'] == switched]
        summary['switch' if switched else 'repeat'] = dict(count=len(group), **{
            k + '_median': statistics.median(r[k] for r in group)
            for k in ('launch_us', 'synchronized_step_us')})
    result = dict(phase=a.phase, exec_share=a.exec_share, source_sha256=source,
                  gpu=a.gpu, claim_id=a.claim_id, prepare_seconds=prepare_seconds,
                  scope='synthetic synchronized replay; not model or pure GPU timing',
                  passed=valid, summary=summary, steps=rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=valid, phase=a.phase, exec_share=a.exec_share, summary=summary)))
    if not valid:
        raise RuntimeError('output mismatch')


if __name__ == '__main__':
    main()
