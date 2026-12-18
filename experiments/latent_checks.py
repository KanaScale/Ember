"""Compare a mixed ragged MLA batch to independent expansion of all per-head K/V."""
def compare(device):
    from types import SimpleNamespace
    import torch
    from ember.cache.latent import LatentLayout, LatentKVStore, AbsorbedAttention, LatentBatch
    torch.manual_seed(22)
    gpu = device=='cuda'
    p = (LatentLayout(1,12,16,32,512,64,128,128) if gpu else
         LatentLayout(1,12,16,4,12,4,8,6,'float32'))
    dtype = getattr(torch,p.dtype)
    def sample(*dims):
        return torch.randn(*dims,device=device,dtype=dtype)
    cache = LatentKVStore(p,device=device)
    u = sample(p.heads,p.nope_dim,p.rank)/(p.rank**.5)
    v = sample(p.heads,p.value_dim,p.rank)/(p.rank**.5)
    model = AbsorbedAttention(p,u,v)
    ws = torch.empty(128<<20,device=device,dtype=torch.uint8) if gpu else None
    batch = LatentBatch(p,workspace=ws,graph_batch=2 if gpu else 0)
    chunks = [SimpleNamespace(start=72,token_ids=(1,)),SimpleNamespace(start=31,token_ids=(2,3,4,5,6))]
    tables = ((4,1,7,3,2),(5,9,8))
    batch.plan(chunks,tables)
    q = sample(6,p.heads,p.nope_dim)
    qr = sample(6,p.heads,p.rope_dim)
    def populate():
        offset = 0
        out = []
        for chunk,blocks in zip(chunks,tables):
            m = len(chunk.token_ids)
            n = chunk.start+m
            c,r = sample(n,p.rank),sample(n,p.rope_dim)
            slots = [blocks[j//p.block_size]*p.block_size+j%p.block_size for j in range(n)]
            cache.write(0,torch.tensor(slots,device=device),c,r)
            key = torch.einsum('lr,hdr->hld',c.float(),u.float())
            key = torch.cat([key,r.float().expand(p.heads,-1,-1)],-1)
            value = torch.einsum('lr,hvr->hlv',c.float(),v.float())
            full = torch.cat([q[offset:offset+m],qr[offset:offset+m]],-1).transpose(0,1).float()
            for j in range(m):
                scores = (full[:,j:j+1]@key[:,:chunk.start+j+1].transpose(1,2))*p.scale
                out.append((scores.softmax(-1)@value[:,:chunk.start+j+1]).squeeze(1))
            offset += m
        return torch.stack(out)
    def evaluate():
        return model(q,qr,cache.paged(0),batch)
    def error(actual,ref):
        diff = ((actual.float()-ref).norm()/ref.norm()).item()
        assert diff<(.02 if gpu else .00001),diff
        return diff
    ref = populate()
    result = dict(contract=p.contract(),relative=error(evaluate(),ref),
                  kv_bytes=cache.latent.nbytes+cache.rope.nbytes,
                  expanded_bytes=p.geometry.total_slots*p.heads*(p.nope_dim+p.rope_dim+p.value_dim)*dtype.itemsize)
    if gpu:
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            captured = evaluate()
        addresses = [t.data_ptr() for t in batch.buffers.values()]
        tables = ((10,11,1,7,3),(9,2,4))
        cache.zero()
        batch.plan(chunks,tables)
        assert addresses==[t.data_ptr() for t in batch.buffers.values()]
        ref = populate()
        graph.replay()
        result['remapped_replay_relative'] = error(captured,ref)
    return result
