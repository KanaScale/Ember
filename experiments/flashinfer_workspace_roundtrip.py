"""Probe workspace identity after independent LOAD and subsequent eager use.

Uses a real FlashInfer cache with byte kernels or an FP8 cuBLAS GEMM.
The checks establish output correctness and cache identity, not performance.
"""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import traceback

from ember.graphs.persistence import ensure_foundry_hook, prepare_foundry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('native', 'save', 'load'), required=True)
    parser.add_argument('--workload', choices=('bytes', 'bmm-fp8'), default='bytes')
    parser.add_argument('--preparation', choices=('lazy', 'prepared'), required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--claim-id', required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--source-label', required=True)
    args = parser.parse_args()
    if args.output.exists() or (args.phase == 'save' and args.archive.exists()):
        parser.error('output/SAVE archive must be new')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if os.environ.get('EMBER_FOUNDRY_REEXEC') != '1':
        from experiments.run_sglang_custom_ar_screen import allocation
        allocation(args.claim_id, [args.gpu], 'claim')
    ensure_foundry_hook(args.phase, 'experiments.flashinfer_workspace_roundtrip')
    import torch
    import foundry
    from flashinfer.utils import _get_stream_cache_buf, _stream_cache_buf
    graph_source = Path(inspect.getfile(foundry.CUDAGraph))
    signature = dict(source_label=args.source_label, preparation=args.preparation, workload=args.workload,
                     foundry_graph_sha256=hashlib.sha256(graph_source.read_bytes()).hexdigest(),
                     flashinfer_utils_sha256=hashlib.sha256(
                         Path(inspect.getfile(_get_stream_cache_buf)).read_bytes()).hexdigest(),
                     versions={n: importlib.metadata.version(n)
                               for n in ('torch', 'flashinfer-python', 'foundry-core')})
    result = dict(phase=args.phase, **signature, gpu=args.gpu, claim_id=args.claim_id,
                  scope='workspace identity only; no model/performance claim', passed=False)
    try:
        if args.phase == 'save':
            args.archive.mkdir(parents=True)
        elif args.phase == 'load':
            saved = json.loads((args.archive / 'workspace.json').read_text())
            saved.setdefault('workload', 'bytes')  # initial byte-only probe archive
            if any(saved[k] != v for k, v in signature.items()):
                raise RuntimeError('archive source/preparation mismatch')
        prepare_foundry(args.phase, str(args.archive), 0x600000000000, '1GB',
                        require_ember_archive=False)
        stream = torch.cuda.Stream()
        foundry.graph.default_capture_stream = stream
        device = torch.device('cuda', 0)
        if args.workload == 'bytes':
            x = torch.full((256,), 7, dtype=torch.uint8, device=device)
            out = torch.empty_like(x)
            name, size = 'ember-roundtrip-workspace', 4096
            pointers = dict(input=x.data_ptr(), output=out.data_ptr())

            def body():
                ws = _get_stream_cache_buf(name, size, device)
                torch.add(x, 1, out=ws[:256])
                out.copy_(ws[:256])

            with torch.cuda.stream(stream):
                torch.add(x, 1, out=out)
                out.copy_(x)
            expected = (8, 9, 13)
        else:
            from flashinfer import bmm_fp8
            from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE
            x = torch.ones((1, 16, 128), device=device).to(torch.float8_e4m3fn)
            weight = torch.ones((1, 128, 128), device=device).to(torch.float8_e4m3fn).transpose(-2, -1)
            a_scale = torch.ones(1, device=device)
            b_scale = torch.ones(1, device=device)
            out = torch.empty((1, 16, 128), device=device, dtype=torch.bfloat16)
            name, size = 'bmm_fp8_workspace', DEFAULT_WORKSPACE_SIZE
            pointers = dict(input=x.data_ptr(), weight=weight.data_ptr(),
                            a_scale=a_scale.data_ptr(), b_scale=b_scale.data_ptr(), output=out.data_ptr())

            def body():
                bmm_fp8(x, weight, a_scale, b_scale, torch.bfloat16, out=out, backend='cublas')

            # Initialize the real backend on the default stream; the separate
            # capture stream still has no cache entry. Both SAVE and LOAD do this.
            body()
            with torch.cuda.stream(stream):
                if args.phase == 'native':
                    torch._C._cuda_getCurrentBlasHandle()
                else:
                    foundry.preallocate_cublas_workspaces()
            expected = (128, 256, 384)
            result.update(gemm_shape=[1, 16, 128, 128], gemm_backend='cublas')
        torch.cuda.synchronize()
        result['requested_workspace_bytes'] = size
        key = (name, device, stream.cuda_stream)
        if args.preparation == 'prepared':
            with torch.cuda.stream(stream):
                prepared = _get_stream_cache_buf(name, size, device)
            torch.cuda.synchronize()
        result['static_pointers'] = pointers
        if args.phase in ('native', 'save'):
            graph = torch.cuda.CUDAGraph() if args.phase == 'native' else foundry.CUDAGraph()
            context = torch.cuda.graph(graph, stream=stream) if args.phase == 'native' else foundry.graph(graph)
            with context:
                body()
            workspace = _stream_cache_buf[key]
            saved = dict(**signature, static_pointers=pointers,
                         workspace_pointer=workspace.data_ptr())
            if args.phase == 'save':
                graph.save(str(args.archive / 'graph.json'))
                foundry.save_graph_manifest(str(args.archive), enable_templates=False)
                foundry.ops.pack_fatbins_to_folder(str(args.archive))
                foundry.ops.set_pack_fatbins_on_exit(False)
                saved['final_alloc_offset'] = foundry.get_current_alloc_offset()
                (args.archive / 'workspace.json').write_text(json.dumps(saved, indent=2) + '\n')
        else:
            if saved['static_pointers'] != pointers:
                raise RuntimeError('LOAD static input/output addresses differ')
            if args.preparation == 'prepared' and prepared.data_ptr() != saved['workspace_pointer']:
                raise RuntimeError('prebuilt workspace address differs')
            graph = foundry.CUDAGraph.load(str(args.archive / 'graph.json'))
        if args.phase != 'native':
            foundry.stop_allocation_region()
        graph.replay()
        torch.cuda.synchronize()
        first = out.flatten().cpu().tolist()
        cached = _stream_cache_buf.get(key)
        result.update(first_output=first, cache_populated_before_eager=cached is not None,
                      restored_workspace_pointer=saved['workspace_pointer'],
                      cache_pointer_before_eager=None if cached is None else cached.data_ptr())
        # A new eager call on the SAME stream must be distinguished from a
        # recovered graph that happens to compute correctly at its old pointer.
        with torch.cuda.stream(stream):
            if args.workload == 'bytes':
                eager_workspace = _get_stream_cache_buf(name, size, device)
                torch.add(x, 2, out=eager_workspace[:256])
                out.copy_(eager_workspace[:256])
            else:
                a_scale.fill_(2)
                body()
                eager_workspace = _stream_cache_buf[key]
        torch.cuda.synchronize()
        eager = out.flatten().cpu().tolist()
        if args.workload == 'bytes':
            x.fill_(12)
        else:
            a_scale.fill_(3)
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        second = out.flatten().cpu().tolist()
        result.update(eager_workspace_pointer=eager_workspace.data_ptr(), eager_output=eager,
                      cache_reuses_restored_workspace=eager_workspace.data_ptr() == saved['workspace_pointer'],
                      second_output=second, passed=first == [expected[0]] * out.numel()
                      and eager == [expected[1]] * out.numel() and second == [expected[2]] * out.numel())
    except Exception as error:
        result.update(error=str(error), traceback=traceback.format_exc())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if not k.endswith('output') and k != 'traceback'}))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
