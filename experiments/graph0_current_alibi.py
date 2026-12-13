"""Lower the representative's first-use alibi initialization with current tensors."""
import time

from ember.bindings.foundry_binary_identity import identify_current_binary
from experiments.graph63_current_operator_lowering import CurrentOperatorCapture


def prepare_current_alibi(runner, scope, arena, adapter, ops, structure):
    import torch
    from flashinfer import utils
    from foundry.integration.sglang import runtime

    # Disposable startup, before requests: publish the newly owned slopes only
    # after its initialization has run. The full graph retains the same output.
    device = torch.device(f'cuda:{scope.device}')
    started = time.monotonic()
    with runtime.allocation_region_suspended():
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            slopes = utils.get_alibi_slopes(16, device=device)
        graph.replay()
        torch.cuda.synchronize()
    handles = adapter.ordered_nodes(graph.raw_cuda_graph())
    if len(handles) != 3 or tuple(slopes.shape) != (16,) or slopes.dtype != torch.float32:
        raise ValueError('current alibi initialization no longer emits three nodes')
    records = []
    for node_id, handle in zip((10, 11, 12), handles):
        record = dict(adapter.kernel_record(int(handle)))
        original = structure.nodes[node_id]
        if (tuple(record['geometry']) != original.launch
                or tuple(record['function_attributes']) != original.function_attributes):
            raise ValueError('current alibi initialization specialization changed')
        crc, binary = ops.copy_current_binary_for_handle(
            record['binary_handle'], record['library_kernel'])
        identity = identify_current_binary(binary, expected_foundry_crc64=crc)
        record.update(node_id=node_id, native_node_handle=int(handle),
                      binary_hash=identity.foundry_crc64,
                      binary_sha256=identity.sha256, binary_bytes=binary)
        records.append(record)
    utils._cache_buf[('alibi_slopes_16', device)] = slopes
    owner = CurrentOperatorCapture(scope, arena, graph, stream, (slopes,),
        runner.model, tuple(records), time.monotonic() - started,
        int(graph.raw_cuda_graph()), 3)
    owner.require_live()
    return owner
