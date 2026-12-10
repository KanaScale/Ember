"""Compare original FlashInfer norm entry and direct CuTe binding by raw bytes."""
import hashlib
import json
import os

import torch
from ember.models.prepared_norm import PreparedNorm


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


torch.cuda.set_device(0)
prepared = PreparedNorm('cuda:0')
rows = {}
for width in (128, 5120):
    source = torch.arange(8 * width, device='cuda', dtype=torch.float32)
    x = ((source % 101) - 50).to(torch.bfloat16).reshape(8, width) / 64
    weight = ((torch.arange(width, device='cuda') % 23) + 1).to(torch.bfloat16) / 16
    residual = torch.full_like(x, 0.125)
    output = prepared.rmsnorm(x, weight, 1e-6)
    prepared.add(x, residual, weight, 1e-6)
    torch.cuda.synchronize()
    rows[width] = {'rms': digest(output), 'add_output': digest(x),
                   'add_residual': digest(residual)}
print(json.dumps({'exact': os.environ.get('EMBER_EXACT_CUTE_NORM') == '1',
                  'contract': prepared.contract, 'digests': rows}), flush=True)
