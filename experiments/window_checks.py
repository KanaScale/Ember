"""Check both planner groups across a non-contiguous chunk/page boundary."""
def compare(folder):
    import torch
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
    from ember.cache.kv_cache import CacheGeometry
    from ember.cache.layer_attention import WindowedKVStore, LayerAttention
    from ember.execution.prefill_attention import PagedChunkAttention
    from experiments.startup_fairness import write
    torch.manual_seed(21)
    cache = WindowedKVStore(CacheGeometry(2,70,16,2,128),windows=(0,1024),
                            device='cuda',dtype=torch.bfloat16,kv_dtype=torch.float8_e4m3fn)
    length = 1057
    blocks = tuple(range(67,0,-1))
    slots = tuple(blocks[t//16]*16+t%16 for t in range(length))
    def sample(*shape):
        return torch.randn(*shape,device='cuda',dtype=torch.bfloat16)
    k,v = sample(length,2,128),sample(length,2,128)
    v[:20] = 12
    for i in range(2):
        cache.write(i,torch.tensor(slots,device='cuda'),k,v)
    key,value = (t.to(cache.key.dtype).float().repeat_interleave(8,1).transpose(0,1) for t in (k,v))
    workspace = torch.empty(128*1024*1024,device='cuda',dtype=torch.uint8)
    errors = []
    for rows in (1,8):
        q = sample(rows,16,128)
        if rows==1:
            planner = LayerAttention(lambda: BatchDecodeWithPagedKVCacheWrapper(
                workspace,use_tensor_cores=True,backend='fa2'),cache.groups)
            meta = [torch.tensor(a,dtype=torch.int32) for a in ([0,len(blocks)],blocks,[1])]
            planner.plan(*meta,num_qo_heads=16,num_kv_heads=2,head_dim=128,page_size=16,
                         q_data_type=q.dtype,kv_data_type=cache.key.dtype)
        else:
            planner = PagedChunkAttention(workspace=workspace,groups=cache.groups)
            planner.plan(past_slots=slots[:-rows],write_slots=slots[-rows:],blocks=blocks,
                         num_qo_heads=16,num_kv_heads=2,head_dim=128,page_size=16,dtype=cache.key.dtype)
        diff = torch.arange(length-rows,length,device='cuda')[:,None]-torch.arange(length,device='cuda')
        for layer,window in enumerate(cache.windows):
            mask = diff>=0
            if window:
                mask &= diff<window
            scores = (q.float().transpose(0,1)@key.transpose(1,2))*128**-.5
            ref = (scores.masked_fill(~mask,-torch.inf).softmax(-1)@value).transpose(0,1)
            out = planner.run(q,cache.paged(layer))
            error = ((out.float()-ref).norm()/ref.norm()).item()
            assert error<.01,(rows,window,error)
            errors.append(dict(rows=rows,window=window,relative=error))
    write(folder/'windows.json',errors)
