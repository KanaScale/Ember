"""Model-free capture probe for FlashInfer 0.7.4's per-stream workspace.

This isolates the allocator boundary; it is not a GEMM or model benchmark.
Run one mode per fresh process under a scheduler claim.
"""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import traceback

from ember.persistence import ensure_foundry_hook, prepare_foundry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('native', 'lazy', 'prepared', 'wrong-stream'), required=True)
    parser.add_argument('--claim-id', required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-label', default='installed-rc5',
                        help='provenance label; record the source commit for a local build')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if os.environ.get('EMBER_FOUNDRY_REEXEC') != '1':
        from experiments.run_sglang_custom_ar_screen import allocation
        allocation(args.claim_id, [args.gpu], 'claim')
    # Re-exec with the driver hook before any CUDA allocation; preserve the
    # physical-device restriction and the allocation checked by this process.
    ensure_foundry_hook('save' if args.mode != 'native' else 'native',
                        'experiments.flashinfer_workspace_probe')
    import torch
    from flashinfer.utils import _get_stream_cache_buf
    foundry_source = importlib.metadata.distribution('foundry-core').locate_file('foundry/graph.py')
    result = dict(mode=args.mode, gpu=args.gpu, claim_id=args.claim_id,
                  source_label=args.source_label,
                  foundry_graph_sha256=hashlib.sha256(foundry_source.read_bytes()).hexdigest(),
                  native_capture_wrapper='_native_graph' in foundry_source.read_text(),
                  scope='allocator/capture boundary only; no GEMM/model/performance claim',
                  versions={n: importlib.metadata.version(n)
                            for n in ('torch', 'flashinfer-python', 'foundry-core')},
                  workspace_source_sha256=hashlib.sha256(
                      Path(inspect.getfile(_get_stream_cache_buf)).read_bytes()).hexdigest())
    try:
        if args.mode != 'native':
            prepare_foundry('save', None, 0x600000000000, '1GB')
            import foundry
        torch.cuda.init()
        stream = torch.cuda.Stream()
        device = torch.device('cuda', 0)
        x = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8)
        out = torch.empty_like(x)
        # Warm ordinary torch kernels, without touching the FlashInfer cache.
        with torch.cuda.stream(stream):
            torch.add(x, 1, out=out)
            out.copy_(x)
        torch.cuda.synchronize()
        if args.mode in ('prepared', 'wrong-stream'):
            preparation_stream = stream if args.mode == 'prepared' else torch.cuda.Stream()
            with torch.cuda.stream(preparation_stream):
                prepared = _get_stream_cache_buf('ember-workspace-probe', 4096, device)
            result['prepared_pointer'] = prepared.data_ptr()
            result['same_preparation_stream'] = preparation_stream == stream
            torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph() if args.mode == 'native' else foundry.CUDAGraph()
        if args.mode != 'native':
            foundry.graph.default_capture_stream = stream
        context = torch.cuda.graph(graph, stream=stream) if args.mode == 'native' else foundry.graph(graph)
        with context:
            workspace = _get_stream_cache_buf('ember-workspace-probe', 4096, device)
            torch.add(x, 1, out=workspace[:256])
            out.copy_(workspace[:256])
        graph.replay()
        torch.cuda.synchronize()
        result['output'] = out.cpu().tolist()
        result['output_correct'] = result['output'] == [(i + 1) % 256 for i in range(256)]
        result['workspace_pointer'] = workspace.data_ptr()
        result['capture_passed'] = True
    except Exception as error:
        result.update(capture_passed=False, error_type=type(error).__name__,
                      error=str(error), traceback=traceback.format_exc())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('traceback', 'output')}))
    # Expected failure is data for this probe, never permission to keep serving.


if __name__ == '__main__':
    main()
