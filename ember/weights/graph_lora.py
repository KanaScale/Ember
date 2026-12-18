"""Archive identity for optional LoRA decode. Values and user names remain deployment data."""
from dataclasses import dataclass

from ember.scheduling.scheduler import StepPlan


@dataclass(frozen=True)
class AdapterStep(StepPlan):
    adapter_slots: tuple[int, ...] = ()


def graph_layout(plans):
    """Union of supported projections, sized offline using prepared plan metadata."""
    if not plans:
        raise ValueError('provide at least one prepared LoRA adapter for graph SAVE')
    targets = {}
    for plan in plans.values():
        for name, (_,rows,cols) in plan['slices'].items():
            if targets.setdefault(name,[rows,cols]) != [rows,cols]:
                raise ValueError('incompatible LoRA projection shapes')
    width = max(p['rank'] for p in plans.values())
    # Small banks retain the original cuBLAS capture and archive format.
    layout = dict(version=3,slots=len(plans),rank=width,targets=dict(sorted(targets.items())))
    if width>=8 or len(targets)>8:
        # Larger split-K shapes may change FP32 accumulation vs. a compact run.
        layout.update(version=5,max_group_rows=16)
    return layout


def prepare_layout(model, adapters):
    from .lora import open_plan
    return graph_layout({key:open_plan(model,path) for key,path in adapters.items()})


def validate_layout(layout, plans):
    if (layout.get('version') not in (3,5) or type(layout.get('slots')) is not int or layout['slots']<1
            or type(layout.get('rank')) is not int or layout['rank']<1 or not layout.get('targets')):
        raise ValueError('invalid LoRA graph layout')
    if not plans:
        return
    need = graph_layout(plans)
    if (need['slots'] > layout['slots'] or need['rank'] > layout['rank'] or
            any(layout['targets'].get(k)!=v for k,v in need['targets'].items())):
        raise ValueError('adapters exceed saved LoRA graph capacity or projection layout')


def graph_batch(layout, ids, bucket):
    """Only replay when each nonzero run matches the captured cuBLAS operation."""
    if layout['version']==3:
        return True
    if bucket>layout['max_group_rows']:
        return False
    if len(ids)==1:
        return bucket==1
    # A singleton inside a larger batch needs GEMV instead of the bucket GEMM.
    return all(not key or (i and ids[i-1]==key) or (i+1<len(ids) and ids[i+1]==key)
               for i,key in enumerate(ids))


class GraphFactors:
    """Own the fixed factors for the entire graph lifetime, including resident reloads."""
    def __init__(self, model, config, rank, step):
        import torch
        from .projection import packed_parameter, shard_bounds
        self.layout = config.lora_graph
        slots, width = self.layout['slots'], self.layout['rank']
        self.ids = step.device_views['decode']['adapters']
        routed = self.layout['version']==5
        low_shape = (step.max_batch,slots*width) if routed else (2,step.max_batch,slots*width)
        self.low = torch.empty(low_shape,dtype=torch.float32,device=self.ids.device)
        self.storage = None
        offsets = {}
        size = 0
        params = model.weights if getattr(model,'from_image',False) else dict(model.named_parameters())
        self.factors, self.projections = {}, {}
        for name, shape in sorted(self.layout['targets'].items()):
            bounds = shard_bounds(name,shape,rank,config.attention_tp_size or config.world_size,model.config)
            rows,cols = (len(range(*s.indices(n))) for s,n in zip(bounds,shape))
            target,region = packed_parameter(name,model.config)
            view = params[target][region]
            if view.shape!=(rows,cols):
                raise ValueError('LoRA graph target differs from local projection: '+name)
            offsets[name] = (target,region,size,rows,cols)
            size += width*(rows+cols)
        if routed:
            self.storage = self.low.new_zeros(slots*size)
        for name,(target,region,start,rows,cols) in offsets.items():
            if routed:
                # Each projection's A is a single cuBLAS operand across slots.
                start *= slots
                mid = start + slots*width*cols
                a = self.storage[start:mid].view(slots,width,cols)
                b = self.storage[mid:mid+slots*width*rows].view(slots,rows,width)
            else:
                a = self.low.new_zeros((slots,width,cols))
                b = self.low.new_zeros((slots,rows,width))
            self.factors[name] = (a,b)
            self.projections.setdefault(target,[]).append((region,a,b))
        self.ids.zero_()

    def register_resources(self, resources):
        resources.contract('lora_decode', self.layout)
        resources.tensor('lora.low',self.low,owner='lora-decode')
        if self.storage is not None:
            resources.tensor('lora.bank',self.storage,owner='lora-decode',content='reload')
            return
        for name,(a,b) in self.factors.items():
            for suffix,tensor in (('A',a),('B',b)):
                resources.tensor('lora.'+name+'.'+suffix,tensor,owner='lora-decode',content='reload')

    def reset(self):
        self.ids.zero_()
        if self.storage is not None:
            self.storage.zero_()
            return
        for a,b in self.factors.values():
            a.zero_()
            b.zero_()

    def clear_slot(self, slot):
        for a,b in self.factors.values():
            a[slot].zero_()
            b[slot].zero_()

    def bind(self, name, slot, a, b, scale):
        dst_a,dst_b = self.factors[name]
        width = a.shape[0]
        x,y = dst_a[slot,:width],dst_b[slot,:,:width]
        x.copy_(a,non_blocking=True)
        y.copy_(b,non_blocking=True).mul_(scale)
        return x,y

    def capture(self, model):
        from .batched_lora import route_projections
        from .lora_kernel import update, routed_update
        if self.storage is not None:
            update = routed_update
        from functools import partial
        return route_projections(model,{key:partial(update,self.ids,self.low,projections)
                                        for key,projections in self.projections.items()})

    def report(self):
        return dict(layout=self.layout, bytes=self.low.nbytes+sum(a.nbytes+b.nbytes for a,b in self.factors.values()),
                    id_ptr=self.ids.data_ptr(), low_ptr=self.low.data_ptr(),
                    factor_ptrs={k:[a.data_ptr(),b.data_ptr()] for k,(a,b) in self.factors.items()})
