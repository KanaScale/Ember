"""Request-only categorical draws. Borrow TP scratch after the final model reduction."""
import torch


def gather(values, collective):
    if collective is None or collective.world_size == 1:
        return values
    # Same communication storage and rank order as the model. Tile when a
    # vocabulary shard exceeds the configured hidden-state workspace.
    world = collective.world_size
    tile = (collective.buffer.numel() // world) // 8 * 8
    parts = []
    for chunk in values.flatten().split(tile):
        block = collective.buffer[:world * chunk.numel()].view(world, -1)
        if collective.multicast_gather:
            torch.ops.symm_mem.multimem_all_gather_out(chunk, collective.group.group_name, block.flatten())
        else:
            block.zero_()
            block[collective.rank].copy_(chunk)
            collective._reduce(block.flatten())
        parts.append(block.clone())
    shards = parts[0] if len(parts)==1 else torch.cat(parts, dim=1)
    return shards.view(world, *values.shape).transpose(0,1).reshape(len(values),-1)


def draw(row, options):
    temp, k, p, uniform, bias, mask, details, allowed = options
    scores = row.to(torch.float64, copy=True)
    for index, value in bias.items():
        scores[index].add_(value)
    for token in mask:
        scores[token] = -torch.inf
    keys = None
    if allowed is not None:
        sparse,payload = allowed
        if not payload:
            scores.fill_(-torch.inf)
        else:
            words = torch.frombuffer(bytearray(payload),dtype=torch.int32).to(scores.device,non_blocking=True)
            if sparse:
                keys = words.long()
                scores = scores.index_select(0,keys)
            else:
                shifts = torch.arange(32,device=scores.device,dtype=torch.int32)
                valid = ((words[:,None]>>shifts)&1).flatten()[:len(scores)]
                scores.masked_fill_(valid==0,-torch.inf)
    if temp:
        scores.sub_(scores.max()).div_(temp)
        token = categorical(scores.clone() if details is not None else scores,k,p,uniform)
    else:
        best, token = scores.max(dim=0)
        token = torch.where(torch.isfinite(best),token,-1)
    chosen = token
    if keys is not None:
        selected = keys.gather(0,token.clamp_min(0).view(1))[0]
        chosen = torch.where(token>=0,selected,token)
    if details is None:
        return chosen
    # Report the distribution before top-k/p truncation. Stable order resolves ties by ID.
    logs = scores.log_softmax(0)
    fields = [chosen.view(1).float(),logs.gather(0,token.clamp_min(0).view(1)).float()]
    if details:
        ids = torch.argsort(scores,descending=True,stable=True)[:details]
        global_ids = keys[ids] if keys is not None else ids
        top = torch.stack((global_ids.float(),logs[ids].float()),dim=1).flatten()
        if len(ids)<details:
            top = torch.nn.functional.pad(top,(0,2*(details-len(ids))),value=-torch.inf)
        fields.append(top)
    return torch.cat(fields)


def categorical(scores,k,p,uniform):
    if k or p < 1:
        scores, order = scores.sort(descending=True, stable=True)
        if k:
            scores = scores[:k]
    cdf = scores.exp_().cumsum(0)
    # Inverse CDF uses the same request-local uniform draw as the CPU backend.
    end = cdf[-1]
    if p < 1:
        last = torch.searchsorted(cdf, p * end).clamp_max_(len(cdf)-1)
        end = cdf.gather(0, last.view(1))[0]
    index = torch.searchsorted(cdf, end * uniform, right=True).clamp_max_(len(cdf)-1)
    token = order.gather(0, index.view(1))[0] if k or p < 1 else index
    return torch.where(torch.isfinite(end), token, -1)


def sample(values, specs, vocab, collective):
    rows = torch.stack([values[i] for i,_ in specs]) if len(specs)!=len(values) else values
    scores = gather(rows, collective)
    if collective is not None and collective.rank:
        return None
    results = [draw(row[:vocab],params) for row,(_,params) in zip(scores,specs,strict=True)]
    if any(params[6] is not None for _,params in specs):
        return torch.cat([r.view(-1).float() for r in results])
    return torch.stack(results)
