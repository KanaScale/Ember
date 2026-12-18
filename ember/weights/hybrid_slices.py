"""Plan checkpoint ranges by head on SAVE. LOAD reads only the local ranges."""
def ranges(name,shape,cfg,rank,tp):
    if name.endswith(('self_attn.k_proj.weight','self_attn.v_proj.weight')):
        from .projection import head_partition
        kv, width = cfg['num_key_value_heads'], cfg['head_dim']
        start,count = head_partition(cfg['num_attention_heads'],kv,tp,rank)
        if shape[0]!=kv*width:
            raise ValueError('incompatible KV projection shape')
        return [0,[[start*width,(start+count)*width]]]
    if name.endswith(('linear_attn.in_proj_qkv.weight','linear_attn.conv1d.weight')):
        k = cfg['linear_num_key_heads']*cfg['linear_key_head_dim']
        v = cfg['linear_num_value_heads']*cfg['linear_value_head_dim']
        widths = (k,k,v)
        axis = 0
    elif name.endswith(('mlp.down_proj.weight','self_attn.o_proj.weight','linear_attn.out_proj.weight')):
        axis,widths = 1,(shape[1],)
    elif name.endswith(('mlp.up_proj.weight','mlp.gate_proj.weight','self_attn.q_proj.weight',
                         'linear_attn.A_log',
                         'linear_attn.dt_bias','linear_attn.in_proj_a.weight',
                         'linear_attn.in_proj_b.weight','linear_attn.in_proj_z.weight')):
        axis,widths = 0,(shape[0],)
    else:
        return None
    if sum(widths)!=shape[axis] or any(n%tp for n in widths):
        raise ValueError('incompatible hybrid TP slice '+name)
    base,parts = 0,[]
    for n in widths:
        start = base+rank*(n//tp)
        parts.append([start,start+n//tp])
        base += n
    return [axis,parts]


def load_local(view,plan):
    import torch
    if plan is None:
        return view[:]
    axis,parts = plan
    chunks = [view[:,a:b] if axis else view[a:b] for a,b in parts]
    return torch.cat(chunks,dim=axis) if len(parts)>1 else chunks[0].contiguous()
