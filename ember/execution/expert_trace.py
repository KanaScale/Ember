"""Idle-only MoE diagnostics. Hooks and events never enter the serving graphs."""
from contextlib import contextmanager


@contextmanager
def measure(model, collective):
    import torch
    from ember.models.expert_parallel import ExpertParallelMLP
    probes = []
    handles = []
    live = []
    output = {}
    ordered = any(getattr(layer.mlp,'logical_partitions',0) for layer in model.model.layers)
    name = 'reduce_expert_groups' if ordered or getattr(model.config,'expert_slots',()) else 'all_reduce'
    reduce = getattr(collective,name)

    def mark():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def begin(layer, args):
        live.append(dict(layer=indices[layer],start=mark()))

    def gate(module, args, values):
        live[-1]['gate'] = values

    def timed(value,**options):
        if not live:
            return reduce(value,**options)
        info = live[-1]
        info['size'] = value.numel()*value.element_size()
        if name=='all_reduce':
            info['partial'] = value
        info['comm'] = mark()
        result = reduce(value,**options)
        info['end'] = mark()
        return result

    def finish(layer,args,result):
        probes.append(live.pop())

    indices = {layer.mlp:i for i,layer in enumerate(model.model.layers)
               if isinstance(layer.mlp,ExpertParallelMLP)}
    try:
        for layer in indices:
            handles.extend((layer.register_forward_pre_hook(begin),
                            layer.gate.register_forward_hook(gate),
                            layer.register_forward_hook(finish)))
        setattr(collective,name,timed)
        yield output
    finally:
        delattr(collective,name)
        for hook in handles:
            hook.remove()
    # Reuse the real router outputs. Compute histograms after the timed pass.
    cfg = model.config
    scores = torch.cat([p['gate'].reshape(-1,cfg.num_experts) for p in probes])
    ids = scores.float().softmax(-1).topk(cfg.num_experts_per_tok,dim=-1).indices.cpu()
    if name=='all_reduce' and collective.world_size>1:
        from .expert_traffic import evaluate
        output['traffic']=evaluate(probes,ids,collective.rank,collective.world_size,cfg.num_experts)
    counts = torch.zeros(cfg.num_hidden_layers,cfg.num_experts,dtype=torch.int64)
    at = 0
    for p in probes:
        end = at+p['gate'].numel()//cfg.num_experts
        counts[p['layer']] += torch.bincount(ids[at:end].flatten(),minlength=cfg.num_experts)
        at = end
    output.update(counts=counts.tolist(),calls=len(probes),
                  compute_ms=sum(p['start'].elapsed_time(p['comm']) for p in probes),
                  reduce_ms=sum(p['comm'].elapsed_time(p['end']) for p in probes),
                  payload_bytes=sum(p['size'] for p in probes))
