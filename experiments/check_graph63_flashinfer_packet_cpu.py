"""Host-only check of the source-derived, fixed 384B FlashInfer packet packer."""

import argparse
import ctypes as C
import json
import math
from pathlib import Path


class Input(C.Structure):
    _fields_ = [
        (name, C.c_uint64) for name in (
            'q', 'k', 'v', 'qo_indptr', 'kv_indptr', 'kv_indices',
            'kv_last_page_len', 'o', 'lse', 'int_workspace', 'float_workspace',
            'int_workspace_nbytes', 'float_workspace_nbytes')
    ] + [
        ('optional', C.c_uint64 * 8), ('plan', C.c_int64 * 15),
        ('k_strides', C.c_int64 * 4), ('v_strides', C.c_int64 * 4),
    ] + [(name, C.c_uint32) for name in (
        'num_qo_heads', 'num_kv_heads', 'page_size', 'head_dim', 'batch_size')
    ] + [(name, C.c_int32) for name in (
        'q_stride_n', 'q_stride_h', 'window_left', 'kv_layout')
    ] + [(name, C.c_double) for name in (
        'logits_soft_cap', 'sm_scale', 'rope_rcp_scale', 'rope_rcp_theta')
    ] + [('token_pos_in_items_len', C.c_int64)]


def value(blob, offset, size=8):
    return int.from_bytes(blob[offset:offset + size], 'little')


def check(library):
    lib = C.CDLL(str(library))
    pack = lib.ember_pack_graph63_flashinfer
    pack.argtypes = (C.POINTER(Input), C.c_void_p, C.c_size_t)
    pack.restype = C.c_int
    inputs = Input()
    for index, name in enumerate((
            'q', 'k', 'v', 'qo_indptr', 'kv_indptr', 'kv_indices',
            'kv_last_page_len', 'o')):
        setattr(inputs, name, 0x100000 + index * 0x10000)
    inputs.int_workspace = 0x700000
    inputs.float_workspace = 0x800000
    inputs.int_workspace_nbytes = inputs.float_workspace_nbytes = 4096
    inputs.plan[:] = (78, 1, 0, 16, 16, 32, 48, 64, 80, 96, 128, 256,
                      112, 1, 0)
    inputs.k_strides[:] = inputs.v_strides[:] = (256, 256, 128, 1)
    inputs.num_qo_heads = 16
    inputs.num_kv_heads = 2
    inputs.page_size = 1
    inputs.head_dim = 128
    inputs.batch_size = 1
    inputs.q_stride_n = 2048
    inputs.q_stride_h = 128
    inputs.window_left = -1
    inputs.kv_layout = 0  # fixed NHD enum in installed FlashInfer
    inputs.sm_scale = 1 / math.sqrt(128)
    inputs.rope_rcp_scale = 1
    inputs.rope_rcp_theta = 1 / 10000

    output = C.create_string_buffer(384)
    if pack(C.byref(inputs), output, 384):
        raise AssertionError('current non-split packet rejected')
    blob = bytes(output)
    if (value(blob, 0) != inputs.q or value(blob, 64) != inputs.k or
            value(blob, 72) != inputs.v or value(blob, 112) != inputs.qo_indptr or
            value(blob, 120) != inputs.o or value(blob, 128) != 0 or
            value(blob, 304) != inputs.int_workspace + inputs.plan[4] or
            value(blob, 360, 4) != 1 or value(blob, 376, 4) != 78 or blob[380] != 0):
        raise AssertionError('source-derived non-split fields disagree')
    inputs.plan[14] = 1
    if pack(C.byref(inputs), output, 384):
        raise AssertionError('current split packet rejected')
    blob = bytes(output)
    if (value(blob, 120) != inputs.float_workspace + inputs.plan[10] or
            value(blob, 128) != inputs.float_workspace + inputs.plan[11] or
            value(blob, 328) != inputs.int_workspace + inputs.plan[7] or
            blob[380] != 1):
        raise AssertionError('split-K launch mutation was not reproduced')
    inputs.plan[10] = 4096
    if pack(C.byref(inputs), output, 384) != 8:
        raise AssertionError('out-of-range current workspace was accepted')
    inputs.plan[10] = 128
    inputs.k_strides[1] = 512
    if pack(C.byref(inputs), output, 384) != 4:
        raise AssertionError('wrong graph-63 KV stride was accepted')
    return {'sizeof_packet': 384, 'nonsplit_fields_checked': True,
            'split_kv_launch_mutation_checked': True,
            'bad_workspace_rejected': True, 'wrong_kv_stride_rejected': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.library.resolve()), sort_keys=True))
