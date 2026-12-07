"""Experimental worker diagnostic, not imported by production serving."""
import torch


def inspect_resources(arena,execution,stream,poison):
    addresses = arena.bound.addresses()
    for name,tensor in arena.tensors.items():
        assert tensor.data_ptr()==addresses[name]
    if poison:
        with torch.cuda.stream(stream):
            for tensor in arena.bound.provider.tensors.values():tensor.fill_(float('nan'))
        stream.synchronize()
    return {'addresses':addresses,'outputs':len(arena.tensors),'slots':len(arena.plan.slots),
            'storage_bytes':arena.plan.storage_bytes,'poisoned':poison,
            'contract':execution.resources.description()['contracts']['operator_resources']}
