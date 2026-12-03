"""CPU-only comparison: current wrapper values vs same SAVE's 384B node pack."""

import argparse
import ctypes as C
import hashlib
import json
import math
from pathlib import Path

from experiments.check_graph63_flashinfer_packet_cpu import Input


WIDTH = {'torch.uint8': 1, 'torch.int32': 4, 'torch.int64': 8,
         'torch.bfloat16': 2, 'torch.float32': 4}
# sizeof(uint_fastdiv)=20 at offset 136, next pointer begins at 160;
# final bool partition_kv is at 380. Original source uses `PagedParams params;`
# and leaves these C++ object padding bytes unspecified.
PADDING = frozenset((*range(156, 160), *range(381, 384)))


def _addr(tensor):
    if not isinstance(tensor, dict) or 'address_observation_only' not in tensor:
        raise ValueError('missing current tensor observation')
    return tensor['address_observation_only']


def _nbytes(tensor):
    if (not isinstance(tensor, dict) or tensor.get('dtype') not in WIDTH or
            not isinstance(tensor.get('shape'), list) or
            any(type(v) is not int or v <= 0 for v in tensor['shape'])):
        raise ValueError('invalid current workspace view')
    return math.prod(tensor['shape']) * WIDTH[tensor['dtype']]


def _input(call):
    m = call['metadata']
    kv = m['kv_cache']
    if (m['wrapper_backend'] != 'fa2' or not m['query_contiguous'] or
            m['k_scale'] not in (None, 1) or m['v_scale'] not in (None, 1) or
            len(kv) != 2 or any(len(x['stride']) not in (3, 4) for x in kv) or
            len(m['plan_info']) != 15 or
            m['alibi_slopes']['shape'] != [16] or
            call['outputs']['shape'] != [1, 2048]):
        raise ValueError('unsupported live FlashInfer specialization/input')
    x = Input()
    x.q = _addr(call['inputs'][0])
    x.k, x.v = (_addr(tensor) for tensor in kv)
    x.qo_indptr = _addr(m['qo_indptr'])
    x.kv_indptr = _addr(m['kv_indptr'])
    x.kv_indices = _addr(m['kv_indices'])
    x.kv_last_page_len = _addr(m['kv_last_page_len'])
    x.o = _addr(call['outputs'])
    x.lse = 0
    x.int_workspace = _addr(m['int_workspace'])
    x.float_workspace = _addr(m['float_workspace'])
    x.int_workspace_nbytes = _nbytes(m['int_workspace'])
    x.float_workspace_nbytes = _nbytes(m['float_workspace'])
    x.optional[2] = _addr(m['alibi_slopes'])
    x.plan[:] = m['plan_info']
    # FlashInfer utils._expand_4d unsqueezes the page-size-one dimension at
    # -3: [pages, heads, dim] -> [pages, 1, heads, dim].
    def expanded_strides(tensor):
        strides = tensor['stride']
        if len(strides) == 3:
            if tensor['shape'][1:] != [2, 128] or strides != [256, 128, 1]:
                raise ValueError('unexpected 3D current KV cache layout')
            return (strides[0], strides[0], strides[1], strides[2])
        return tuple(strides)

    x.k_strides[:] = expanded_strides(kv[0])
    x.v_strides[:] = expanded_strides(kv[1])
    x.num_qo_heads, x.num_kv_heads = 16, 2
    x.page_size, x.head_dim, x.batch_size = 1, 128, 1
    x.q_stride_n, x.q_stride_h = 2048, 128
    x.window_left = m['window_left']
    x.kv_layout = 0
    x.logits_soft_cap = m['logits_soft_cap'] or 0
    x.sm_scale = m['scale']
    x.rope_rcp_scale = 1 / (m['rope_scale'] or 1)
    x.rope_rcp_theta = 1 / (m['rope_theta'] or 1e4)
    x.token_pos_in_items_len = 0
    return x


def compare(graph, trace, library):
    lib = C.CDLL(str(library.resolve()))
    pack = lib.ember_pack_graph63_flashinfer
    pack.argtypes = (C.POINTER(Input), C.c_void_p, C.c_size_t)
    pack.restype = C.c_int
    results = []
    for call in trace['calls']:
        if call['scope'] != 'attention':
            continue
        nodes = [graph['nodes'][i] for i in call['nodes']
                 if 'BatchPrefillWithPagedKVCacheKernel' in
                 graph['nodes'][i].get('params', {}).get('function_name', '')]
        if len(nodes) != 1:
            raise ValueError('attention call has no unique paged-prefill kernel')
        node = nodes[0]
        actual = bytes.fromhex(node['params']['kernelParams'][0]['value_hex'])
        if len(actual) != 384:
            raise ValueError('live attention ABI size changed')
        inp = _input(call)
        output = C.create_string_buffer(384)
        code = pack(C.byref(inp), output, 384)
        if code:
            results.append({'node_id': node['id'], 'layer_id': call['metadata']['layer_id'],
                            'packer_error': code})
            continue
        packed = bytes(output)
        differences = [i for i in range(384) if actual[i] != packed[i]]
        results.append({'node_id': node['id'], 'layer_id': call['metadata']['layer_id'],
                        'actual_sha256': hashlib.sha256(actual).hexdigest(),
                        'packed_sha256': hashlib.sha256(packed).hexdigest(),
                        'different_offsets': differences,
                        'semantic_different_offsets': [i for i in differences
                                                       if i not in PADDING]})
    if len(results) != 64:
        raise ValueError('incomplete attention packet comparison')
    return {'version': 1, 'graph_index': 63, 'attention_nodes': 64,
            'exact_matches': sum(not row.get('different_offsets') and
                                 not row.get('packer_error') for row in results),
            'semantic_matches': sum(not row.get('semantic_different_offsets') and
                                    not row.get('packer_error') for row in results),
            'ignored_cpp_padding_offsets': sorted(PADDING),
            'rows': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph', 'trace', 'library', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = compare(json.loads(args.graph.read_text()),
                     json.loads(args.trace.read_text()), args.library)
    result['source_sha256'] = {name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
                               for name in ('graph', 'trace', 'library')}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f"{result['semantic_matches']}/64 semantic attention packets; "
          f"{result['exact_matches']}/64 byte-exact")
    if result['semantic_matches'] != 64:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
