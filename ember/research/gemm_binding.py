"""Replace only GEMM argument sections using library-generated call parameters.

Non-GEMM sections are explicitly still capture-backed. No pointer scanning or
whole-archive reconstruction is performed here.
"""
import struct
from ember.resources.mapped_ranges import MappedRangeIndex

from .direct_template import container, sections
from ember.bindings.gemm_calls import CopyCall, GemmCall, MatrixView, OperatorCall, SGLANG_OPERATORS, TensorView


def _check_parsed_call(call, document, verify_identity):
    if document['version'] != 1:
        raise ValueError('operator call version mismatch')
    if verify_identity:
        if call.document()['identity'] != document['identity']:
            raise ValueError('operator call identity mismatch')
    else:
        # The caller has verified the containing qualified artifact's SHA256.
        # Geometry/ABI validation still applies; no serialize/hash round trip.
        call.validate()
    return call


def parse_call(document, *, verify_identity=True):
    raw = document['call']
    if raw['operator'] in SGLANG_OPERATORS:
        tensors=tuple(TensorView(v['resource'],v['offset'],tuple(v['shape']),tuple(v['stride']),v['dtype']) for v in raw['tensors'])
        call=OperatorCall(raw['operator'],raw['schema'],tensors,tuple(raw['arguments']),raw['keywords'])
        return _check_parsed_call(call, document, verify_identity)
    if raw['operator']=='aten.mm':
        cls,fields,view_cls=GemmCall,('left','right','output'),MatrixView
    elif raw['operator']=='aten.copy_':
        cls,fields,view_cls=CopyCall,('source','destination'),TensorView
    else:
        raise ValueError('unsupported operator recipe')
    views = [view_cls(v['resource'], v['offset'], tuple(v['shape']), tuple(v['stride']), v['dtype'])
             for key in fields for v in [raw[key]]]
    call = cls(*views, operator=raw['operator'])
    return _check_parsed_call(call, document, verify_identity)


def require_mapped(view, ranges):
    """Require the full strided extent in the union of live VMM mappings."""
    end = view.bytes_required
    if isinstance(ranges, MappedRangeIndex):
        if ranges.contains(view.offset, end):
            return
        raise ValueError('matrix extent intersects an unmapped arena range')
    cursor = view.offset
    for start, size in sorted(ranges):
        if start > cursor:
            break
        if start + size > cursor:
            cursor = start + size
        if cursor >= end:
            return
    raise ValueError('matrix extent intersects an unmapped arena range')


def replace_arguments(common, binding, replacements):
    shared, bound = sections(common), sections(binding)
    data, extra = bytearray(bound[4]), bytearray(bound[5])
    seen = set()
    for index, reference, generated in replacements:
        if index in seen or index < 0 or (index+1)*168 > len(shared[1]):
            raise ValueError('duplicate or invalid GEMM node')
        seen.add(index)
        node = shared[1][index*168:(index+1)*168]
        if node[4]==1:
            if generated.get('type')!='MemsetNode' or any(generated['params'][k]!=reference['params'][k]
                for k in ('elementSize','height','pitch','value','width')):
                raise ValueError('library memset layout differs from template')
            continue  # Explicit CUDA memset ABI; validated current library workspace.
        if node[4] != 0:
            raise ValueError('GEMM owns a non-kernel node')
        # Library decisions must agree with the common topology and attributes.
        for field in ('function_name', 'geometry', 'cluster'):
            if generated[field] != reference[field]:
                raise ValueError(f'GEMM lowering changed {field}: {generated[field]} != {reference[field]}')
        offset, count, extra_offset, extra_size = struct.unpack_from('<IIII', node, 128)
        args = generated['arguments']
        if count != len(args) or len(generated['extra']) != extra_size:
            raise ValueError('GEMM argument layout changed')
        for i, arg in enumerate(args):
            start, size = struct.unpack_from('<II', shared[3], offset+i*8)
            if extra_offset != 0xffffffff:
                # Extra-style entries describe offsets inside the packed buffer;
                # they are not ranges in KERNEL_PARAM_DATA.
                if 'bytes' in arg or (start,size)!=(arg['offset'],arg['size']):
                    raise ValueError('GEMM changed parameter representation')
                continue
            value = arg.get('bytes')
            if value is None or len(value)!=size or start+size>len(data):
                raise ValueError('invalid generated parameter size')
            data[start:start+size] = value
        if extra_size:
            if extra_offset+extra_size>len(extra):
                raise ValueError('invalid GEMM extra range')
            extra[extra_offset:extra_offset+extra_size] = generated['extra']
    bound[4], bound[5] = bytes(data), bytes(extra)
    return container(bound)


def erase_arguments(common,binding,indices):
    """Remove the selected captured arguments before any model process starts."""
    shared,bound=sections(common),sections(binding)
    data,extra=bytearray(bound[4]),bytearray(bound[5])
    seen=set()
    for index in indices:
        if index in seen or index<0 or (index+1)*168>len(shared[1]):
            raise ValueError('duplicate or invalid operator node')
        seen.add(index)
        node=shared[1][index*168:(index+1)*168]
        if node[4]==1: continue  # Memset uses explicit node fields, not opaque arguments.
        if node[4]!=0: raise ValueError('operator owns an unsupported node')
        offset,count,extra_offset,extra_size=struct.unpack_from('<IIII',node,128)
        if extra_offset!=0xffffffff:
            if extra_offset+extra_size>len(extra): raise ValueError('invalid extra range')
            extra[extra_offset:extra_offset+extra_size]=bytes(extra_size)
        else:
            for i in range(count):
                start,size=struct.unpack_from('<II',shared[3],offset+i*8)
                if start+size>len(data): raise ValueError('invalid parameter range')
                data[start:start+size]=bytes(size)
    bound[4],bound[5]=bytes(data),bytes(extra)
    return container(bound)
