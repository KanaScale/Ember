"""Compile and compare the same JIT QKNorm run and descriptor paths."""
import json
import sys
import torch

from sglang.kernels.ops.layernorm.norm import _jit_qknorm_module
from ember.bindings.launch_descriptor import StructuredLaunchDescriptor

q = torch.randn(1, 16, 128, device='cuda', dtype=torch.bfloat16)
k = torch.randn(1, 2, 128, device='cuda', dtype=torch.bfloat16)
qw = torch.ones(128, device='cuda', dtype=torch.bfloat16)
kw = torch.ones(128, device='cuda', dtype=torch.bfloat16)
module = _jit_qknorm_module(128, torch.bfloat16)
before = (q.clone(), k.clone())
wire = tuple(int(x) for x in module.ember_describe_qknorm(q, k, qw, kw, 1e-6))
descriptor = StructuredLaunchDescriptor.from_backend(wire)
bound = descriptor.bind({0: q.data_ptr(), 1: k.data_ptr(),
                         2: qw.data_ptr(), 3: kw.data_ptr()})
assert torch.equal(q, before[0]) and torch.equal(k, before[1])
sys.path.insert(0, '/home/kanascale/Ember/experiments/runs/graph63-current-native-20261201/adapter-build-v2order')
import ember_gemm_resource_view as adapter
stream = torch.cuda.Stream()
graph = torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(graph, stream=stream):
    module.qknorm(q, k, qw, kw, 1e-6)
node = adapter.kernel_record(adapter.ordered_nodes(graph.raw_cuda_graph())[0])
descriptor.check_abi(tuple((arg['offset'], arg['size']) for arg in node['arguments']))
assert descriptor.function == node['function_handle']
assert descriptor.geometry == tuple(node['geometry'])
assert tuple(arg['bytes'] for arg in node['arguments']) == bound
module.qknorm(q, k, qw, kw, 1e-6)
torch.cuda.synchronize()
print(json.dumps(dict(wire_version=wire[0], function=wire[1], word_count=len(wire),
                      capture_parameter_equal=True,
                      q_changed=not torch.equal(q, before[0]),
                      k_changed=not torch.equal(k, before[1]))))
