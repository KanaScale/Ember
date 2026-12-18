"""On-device resources diagnostics for an idle worker."""
import hashlib


def audit_worker(graphs, prefill, *, poison=False):
    import torch
    records, tensors = [], []
    for bucket, entry in graphs.entries.items():
        if entry.float_workspace is not None:
            tensors.append(entry.float_workspace)
            records.append(dict(name=f'decode.{bucket}.float', address=entry.float_workspace.data_ptr(),
                                bytes=entry.float_workspace.numel(),
                                backend=getattr(entry.decode_attention, '_backend', None)))
    if prefill.attention is not None:
        workspace = prefill.attention.workspace
        tensors.append(workspace)
        records.append(dict(name='prefill.float', address=workspace.data_ptr(), bytes=workspace.numel(),
                            backend=getattr(prefill.attention.wrapper, '_backend', None)))
    torch.cuda.synchronize()
    arena = graphs.execution.activation_arena
    if poison:
        for tensor in {t.data_ptr(): t for t in tensors}.values():
            tensor.fill_(165)
        if arena is not None:
            for tensor in arena.bound.provider.tensors.values():
                tensor.fill_(float('nan'))
        step = graphs.execution.step_resources
        if step is not None:
            for bound in (step.host,step.device,step.metadata):
                for tensor in bound.provider.tensors.values():
                    tensor.fill_(1000000)
        torch.cuda.synchronize()
    plan = getattr(graphs.execution, 'workspace_plan', None)
    execution = graphs.execution.resources
    execution.bound.require(execution.ready_requirements, execution.scope)
    free, total = torch.cuda.mem_get_info()
    return dict(resources=records, unique_workspace_bytes=sum({r['address']:r['bytes'] for r in records}.values()),
        activation_arena=arena.report() if arena is not None else None,
        resource_memory=graphs.execution.memory_report(),
        allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
        device_used=total-free, peak_allocated=torch.cuda.max_memory_allocated(),
        plan=plan.description() if plan is not None else None,
        execution_resources=dict(digest=execution.digest,
            logical_resources=len(execution.plan.resources), physical_storages=len(execution.plan.slots),
            physical_bytes=execution.plan.storage_bytes, views=execution.views,
            graph_pins=sorted(execution.bound._pins), readiness_checked=True),
        plan_digest=plan.digest if plan is not None else None)
