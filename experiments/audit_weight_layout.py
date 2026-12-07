"""One rank of Qwen3-32B: actual allocator backing with/without packed weights."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from ember.models.qwen3 import Qwen3Config
from ember.models.dense_tp import load_dense_tp

parser = argparse.ArgumentParser()
parser.add_argument('--packed', action='store_true')
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
directory = '/home/kanascale/models/Qwen3-32B'
model = load_dense_tp(directory, Qwen3Config.from_directory(directory),
    SimpleNamespace(rank=0, world_size=4), decode_fastpath=True, weight_packing=args.packed)
torch.cuda.synchronize()
torch.cuda.empty_cache()
snapshot = torch.cuda.memory_snapshot()
parameters = list(model.parameters())
roots = {p.untyped_storage().data_ptr(): p.untyped_storage().nbytes() for p in parameters}
segments = [s for s in snapshot if any(s['address'] <= a < s['address']+s['total_size'] for a in roots)]
result = {'packed': args.packed, 'allocated_bytes': torch.cuda.memory_allocated(),
    'reserved_bytes': torch.cuda.memory_reserved(), 'weight_storage_count': len(roots),
    'weight_storage_bytes': sum(roots.values()), 'weight_segment_bytes': sum(s['total_size'] for s in segments),
    'weight_segment_count': len(segments),
    'parameter_bytes': sum(p.numel()*p.element_size() for p in parameters),
    'aligned_256': all(p.data_ptr()%256==0 for p in parameters)}
# Check the same scattered values from every loaded parameter without retaining GPU clones.
result['samples'] = {n: p.flatten()[::max(1,p.numel()//16)][:16].tolist() for n,p in model.named_parameters()}
if args.packed:
    result['layout'] = model.weight_layout.description()
    model.weight_layout.close()
args.out.write_text(json.dumps(result, indent=2))
