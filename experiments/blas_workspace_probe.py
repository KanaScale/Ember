"""Read-only workspace ownership audit; used only in an experimental worker overlay."""
import os
import torch

torch.ops.load_library(os.environ['EMBER_BLAS_AUDIT_LIBRARY'])
history = []


def snapshot(label, stream=None, execution=None):
    workspaces = [dict(zip(('kind','handle','stream','address','bytes','device'), row))
                  for row in torch.ops.ember_blas_audit.snapshot()]
    segments = torch.cuda.memory_snapshot()
    for row in workspaces:
        row['segments'] = [s for s in segments
                           if s['address'] <= row['address'] < s['address']+s['total_size']]
    result = {'phase':label,'workspaces':workspaces,
              'allocated':torch.cuda.memory_allocated(),'reserved':torch.cuda.memory_reserved()}
    if stream is not None:result['worker_stream'] = stream.cuda_stream
    if execution is not None:
        result['attention_addresses'] = execution.workspace_resources.addresses()
        result['attention_bytes'] = execution.workspace_plan.storage_bytes
    history.append(result)
    return {'history':history}
