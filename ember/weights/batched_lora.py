"""Request-scoped LoRA on dense projections. No changes to base weights or graph operands."""
from contextlib import contextmanager
from functools import partial

import torch
from torch.nn.functional import linear

from .lora import _read, _views
from .projection import packed_parameter


class AdapterBank:
    def __init__(self, model, config, rank, plans, graph=None, *, first_slot=0):
        self.targets = {}
        self.names = {}
        self.bytes = 0
        for slot,(alias, plan) in enumerate(plans.items(),first_slot):
            factors, _ = _read(plan)
            for name, _, (row,col), view in _views(model,config,rank,plan):
                key = name.removesuffix('.weight')
                target, region = packed_parameter(name,model.config) if config.optimized else (name,slice(None))
                a,b = factors[key+'.A'][:,col],factors[key+'.B'][row]
                if a.shape!=(plan['rank'],view.shape[1]) or b.shape!=(view.shape[0],plan['rank']):
                    raise ValueError('invalid local adapter factors')
                if graph is not None:
                    a,b = graph.bind(name,slot,a,b,plan['scale'])
                else:
                    a = a.to(device=view.device,dtype=torch.float32).contiguous()
                    b = b.to(device=view.device,dtype=torch.float32)*plan['scale']
                self.targets.setdefault(alias,[]).append((target,region,a,b))
                self.bytes += a.nbytes+b.nbytes
            self.names[alias] = plan['digest']

    def change(self,model,config,rank,graph,command):
        alias,slot = command['alias'],command['slot']-1
        if command['op']=='unbind_adapter':
            for _,_,a,b in self.targets.pop(alias,()):
                self.bytes -= a.nbytes+b.nbytes
            self.names.pop(alias,None)
            graph.clear_slot(slot)
            return dict(slot=slot+1)
        try:
            part = AdapterBank(model,config,rank,{alias:command['plan']},graph,first_slot=slot)
        except (OSError, ValueError, KeyError) as exc:
            # A failed stage is rolled back on all ranks by the coordinator.
            return dict(binding_error=str(exc))
        self.targets.update(part.targets)
        self.names.update(part.names)
        self.bytes += part.bytes
        return dict(digest=self.names[alias],slot=slot+1)

    def report(self):
        return dict(digests=self.names, bytes=self.bytes)

    @contextmanager
    def route(self, model, aliases, tasks, prefill):
        # Chunk order is the packed prefill order. Decode padding has no adapter.
        spans = {}
        offset = 0
        for alias, task in zip(aliases,tasks,strict=True):
            end = offset + (len(task.token_ids) if prefill else 1)
            if alias is not None:
                group = spans.setdefault(alias,[])
                if group and group[-1].stop==offset:
                    group[-1] = slice(group[-1].start,end)
                else:
                    group.append(slice(offset,end))
            offset = end
        updates = {}
        for alias, slices in spans.items():
            for name,region,a,b in self.targets[alias]:
                updates.setdefault(name,[]).append((slices,region,a,b))
        with route_projections(model,updates):
            yield


@contextmanager
def route_projections(model, updates):
    if getattr(model,'from_image',False):
        stack = model.model
        stack.lora_rows = ImageRows({model.weights[k].data_ptr():v for k,v in updates.items()})
        try:
            yield
        finally:
            del stack.lora_rows
    else:
        # Operator-resource modules can own a prebound forward. Restore it exactly.
        saved = []
        try:
            for key, rows in updates.items():
                layer = model.get_submodule(key.removesuffix('.weight'))
                saved.append((layer,vars(layer).get('forward')))
                layer.forward = partial(_forward,layer,layer.forward,rows)
            yield
        finally:
            for layer,original in saved:
                if original is None:
                    del layer.forward
                else:
                    layer.forward = original


def _add(x, out, updates):
    if callable(updates):
        return updates(x,out)
    x = x.reshape(-1,x.shape[-1])
    dest = out.view(-1,out.shape[-1])
    for slices,region,a,b in updates:
        for span in slices:
            part = dest[span,region]
            low = linear(x[span].float(),a)
            part.copy_(torch.addmm(part.float(),low,b.t()))
    return out


def _reduce(collective, x, weight, updates):
    # Apply the row-parallel update before AllReduce, including delayed ReduceNorm.
    stage = collective.linear_unreduced(x,weight)
    _add(x,stage,updates)
    if collective.linear_reduce == collective.linear_unreduced:
        return stage
    return collective._finish_reduce(stage,stage.shape,borrow=collective.borrow_reduce_output)


def _forward(layer, original, updates, x):
    if hasattr(layer,'packed_operator'):
        return original(x,update=partial(_add,updates=updates))
    if getattr(layer,'direct_reduce',False):
        return _reduce(layer.collective,x,layer.weight,updates)
    if hasattr(layer,'collective'):
        local = linear(x,layer.weight,layer.bias)
        return layer.collective.all_reduce(_add(x,local,updates))
    return _add(x,original(x),updates)


class ImageRows:
    """The two image streams share the same packed parameter addresses."""
    def __init__(self, updates):
        self.updates = updates

    def mm(self, x, matrix, *, out):
        torch.mm(x,matrix,out=out)
        updates = self.updates.get(matrix.data_ptr())
        return _add(x,out,updates) if updates else out

    def reduce(self, collective, x, weight):
        updates = self.updates.get(weight.data_ptr())
        if updates:
            return _reduce(collective,x,weight,updates)
        return collective.linear_reduce(x,weight)
