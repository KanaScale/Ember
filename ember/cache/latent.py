"""Paged multi-head latent attention. RoPE is applied by the model before write/run."""
from dataclasses import asdict, dataclass

from .kv_cache import CacheGeometry, PagedKVStore


@dataclass(frozen=True)
class LatentLayout:
    layers: int
    blocks: int
    block_size: int
    heads: int
    rank: int
    rope_dim: int
    nope_dim: int
    value_dim: int
    dtype: str = 'bfloat16'
    rope_storage: int = 0

    @property
    def stored_rope(self):
        return self.rope_storage or self.rope_dim

    def __post_init__(self):
        if (self.blocks<2 or self.stored_rope<self.rope_dim or min(self.layers,self.block_size,self.heads,self.rank,
                self.rope_dim,self.nope_dim,self.value_dim)<1 or self.dtype not in ('bfloat16','float32')):
            raise ValueError('invalid latent KV layout')

    @property
    def scale(self):
        return (self.nope_dim+self.rope_dim)**-0.5

    @property
    def geometry(self):
        return CacheGeometry(self.layers,self.blocks,self.block_size,1,self.rank+self.stored_rope)

    def resources(self):
        from ember.resources.resource_manifest import StorageSpec, _WIDTH
        from ember.resources.resource_schema import ResourceSpec
        base = self.layers*self.geometry.total_slots*_WIDTH[self.dtype]
        return tuple(ResourceSpec(name,'kv-cache',StorageSpec(name,base*dim,self.dtype,initialization='zero'),
                                  restore_content='zero')
                     for name,dim in (('kv:latent',self.rank),('kv:rope',self.stored_rope)))

    def contract(self):
        data = asdict(self)
        if not self.rope_storage:
            data.pop('rope_storage')
        return dict(version=1,kind='mla-split',layout=data)

    @classmethod
    def restore(cls,record):
        if record.get('version')!=1 or record.get('kind')!='mla-split':
            raise ValueError('incompatible MLA layout')
        return cls(**record['layout'])


class LatentKVStore(PagedKVStore):
    """One latent vector and one rotated key per token. All heads share them."""
    def __init__(self,layout,*,device,elastic=False,foundry=False):
        import torch
        self.layout = layout
        self.virtual = None
        self.geometry = layout.geometry
        self.compute_dtype = getattr(torch,layout.dtype)
        if elastic:
            from .kv_vmm import KVVirtualMemory
            self.virtual = KVVirtualMemory(self.geometry,self.compute_dtype,split=(layout.rank,layout.stored_rope))
            self.key = self.latent = self.virtual.key
            self.rope = self.virtual.value
            if foundry:
                from foundry import ops
                ops.note_reserved_allocation(self.virtual.base,self.virtual.plan.virtual_bytes)
            return
        self.latent,self.rope = (torch.zeros(layout.layers,self.geometry.total_slots,dim,
            device=device,dtype=self.compute_dtype) for dim in (layout.rank,layout.stored_rope))
        self.key = self.latent  # Device and dtype anchor for common step preparation.

    def decode_plan(self,entry):
        return LatentDecode(self.layout,entry)

    def prefill_plan(self,workspace,*,graph_batch=0,buffers=None):
        return LatentPrefill(self.layout,workspace=workspace,graph_batch=graph_batch,buffers=buffers)

    def reference(self,positions,slots,context):
        return LatentReference(self.layout,slots,context)

    def write(self,layer,slots,latent,rope):
        if self.virtual is not None:
            page = self.layout.block_size
            where = slots//page,slots%page
            self.latent[layer][where] = latent
            self.rope[layer][where] = rope
            return
        self.latent[layer].index_copy_(0,slots,latent)
        self.rope[layer].index_copy_(0,slots,rope)

    def paged(self,layer):
        p = self.layout
        return (self.latent[layer].view(p.blocks,p.block_size,p.rank),
                self.rope[layer].view(p.blocks,p.block_size,p.stored_rope))

    def copy_pages(self,copies):
        for copy in copies:
            if self.virtual is not None:
                for t in (self.latent,self.rope):
                    t[:,copy.destination,:copy.tokens].copy_(t[:,copy.source,:copy.tokens])
                continue
            start = copy.source*self.layout.block_size
            end = copy.destination*self.layout.block_size
            for t in (self.latent,self.rope):
                t[:,end:end+copy.tokens].copy_(t[:,start:start+copy.tokens])

    def zero(self):
        if self.virtual is not None:
            return self.virtual.zero()
        self.latent.zero_()
        self.rope.zero_()

    def register_resources(self,resources):
        resources.contract('latent_kv',self.layout.contract())
        resources.tensor('kv:latent',self.latent,owner='kv-cache')
        resources.tensor('kv:rope',self.rope,owner='kv-cache')
        super().register_resources(resources)

    def close(self):
        super().close()
        self.latent = self.rope = None


class AbsorbedAttention:
    """Absorb the per-head K up-projection into Q and apply V after attention."""
    def __init__(self,layout,key_up,value_up):
        if (tuple(key_up.shape)!=(layout.heads,layout.nope_dim,layout.rank)
                or tuple(value_up.shape)!=(layout.heads,layout.value_dim,layout.rank)
                or key_up.device!=value_up.device or key_up.dtype!=value_up.dtype
                or str(key_up.dtype)!='torch.'+layout.dtype):
            raise ValueError('invalid MLA projection weights')
        self.layout = layout
        self.key_up = key_up
        self.value_up = value_up.transpose(1,2)

    def __call__(self,q_nope,q_rope,pages,plan):
        query = q_nope.transpose(0,1).bmm(self.key_up).transpose(0,1).contiguous()
        result = plan.run(query=(query,q_rope),kv_cache=pages)
        return result.transpose(0,1).bmm(self.value_up).transpose(0,1).contiguous()


class LatentBatch:
    """Consume the same absolute block tables as dense chunked prefill and decode."""
    def __init__(self,layout,*,workspace=None,graph_batch=0,buffers=None):
        self.layout = layout
        self.wrapper = None
        self.graph_batch = graph_batch
        self.buffers = buffers or {}
        if graph_batch<0 or (graph_batch and workspace is None):
            raise ValueError('graph mode requires a device workspace and positive batch size')
        if workspace is not None:
            from flashinfer.mla import BatchMLAPagedAttentionWrapper
            self.device = workspace.device
            if graph_batch and not buffers:
                import torch
                def ints(n):
                    return torch.empty(n,dtype=torch.int32,device=self.device)
                self.buffers = dict(qo_indptr=ints(graph_batch+1),kv_indptr=ints(graph_batch+1),
                                    kv_indices=ints(graph_batch*(layout.blocks-1)),kv_len_arr=ints(graph_batch))
            self.wrapper = BatchMLAPagedAttentionWrapper(workspace,use_cuda_graph=bool(graph_batch),**self.buffers)

    def plan(self,chunks,tables):
        import torch
        from ember.execution.prefill_attention import batch_page_metadata
        p = self.layout
        if not chunks or len(chunks)!=len(tables):
            raise ValueError('invalid MLA batch')
        if self.graph_batch and len(chunks)!=self.graph_batch:
            raise ValueError('MLA graph batch differs from capture')
        qo,kv,indices,_ = batch_page_metadata(chunks,tables,p.block_size)
        lengths = [c.start+len(c.token_ids) for c in chunks]
        for i,n in enumerate(lengths):
            if (qo[i]>=qo[i+1] or n<qo[i+1]-qo[i] or
                    kv[i+1]-kv[i]!=(n+p.block_size-1)//p.block_size):
                raise ValueError('invalid MLA page table extent')
        if len(indices)!=kv[-1] or min(indices)<1 or max(indices)>=p.blocks or any(
                not 0<kv[i+1]-kv[i]<=min(len(t),p.blocks-1) for i,t in enumerate(tables)):
            raise ValueError('invalid MLA physical page')
        if self.wrapper is not None:
            self._bind(qo,kv,indices,lengths)
        else:
            self.spans = []
            for i,n in enumerate(lengths):
                slots = [indices[kv[i]+j//p.block_size]*p.block_size+j%p.block_size for j in range(n)]
                self.spans.append((qo[i],qo[i+1],slots))

    def _bind(self,qo,kv,indices,lengths):
        import torch
        from flashinfer.mla import MLAPlanMetadata
        p = self.layout
        data = MLAPlanMetadata.csr(*(torch.as_tensor(v,device=self.device,dtype=torch.int32)
                                     for v in (qo,kv,indices,lengths)))
        dtype = getattr(torch,p.dtype)
        self.wrapper.plan(metadata=data,num_heads=p.heads,head_dim_ckv=p.rank,head_dim_kpe=p.stored_rope,
                          page_size=p.block_size,causal=True,sm_scale=p.scale,q_data_type=dtype,
                          kv_data_type=dtype,query_layout='split',kv_cache_layout='split')

    def run(self,*,query,kv_cache):
        if self.wrapper is not None:
            return self.wrapper.run(query=query,kv_cache=kv_cache)
        import torch
        q,qr = query
        result = []
        for start,end,slots in self.spans:
            c,r = (t.flatten(0,1)[slots].float() for t in kv_cache)
            scores = q[start:end].transpose(0,1).float()@c.T + qr[start:end].transpose(0,1).float()@r.T
            future = torch.ones((end-start,len(slots)),device=q.device,dtype=torch.bool).triu(len(slots)-(end-start)+1)
            prob = (scores*self.layout.scale).masked_fill(future,-torch.inf).softmax(-1)
            result.append((prob@c).transpose(0,1))
        return torch.cat(result).to(q.dtype)


class LatentDecode(LatentBatch):
    """The fixed last-page buffer holds full sequence lengths in an MLA graph."""
    def __init__(self,layout,entry):
        import torch
        self.qo = torch.arange(entry.batch+1,dtype=torch.int32,device=entry.float_workspace.device)
        entry.qo_indptr = torch.empty_like(self.qo)
        super().__init__(layout,workspace=entry.float_workspace,graph_batch=entry.batch,
            buffers=dict(qo_indptr=entry.qo_indptr,kv_indptr=entry.page_indptr,
                         kv_indices=entry.page_indices,kv_len_arr=entry.last_page_len))

    @property
    def _int_workspace_buffer(self):
        return self.wrapper._int_workspace_buffer

    def plan(self,kv,indices,last,**kwargs):
        lengths = (kv[1:]-kv[:-1]-1)*self.layout.block_size+last
        self._bind(self.qo,kv,indices,lengths)


class LatentPrefill(LatentBatch):
    def __init__(self,layout,*,workspace,graph_batch=0,buffers=None):
        from dataclasses import replace
        # A tile ending part-way through a head group can drop a visible key
        # at an aligned KV boundary. Make each 64/128-row tile end on a token.
        self.heads = layout.heads
        aligned = 1 << (self.heads-1).bit_length()
        self.extra = aligned-self.heads
        super().__init__(replace(layout,heads=aligned),workspace=workspace,graph_batch=graph_batch,buffers=buffers)

    def graph_layout(self):
        return tuple(self.wrapper._plan_info)

    def graph_buffers(self):
        return dict(self.buffers,workspace=self.wrapper._int_workspace_buffer)

    def run(self,*,query,kv_cache):
        if self.extra:
            from torch.nn.functional import pad
            query = tuple(pad(t,(0,0,0,self.extra)) for t in query)
        return self.wrapper.run(query=query,kv_cache=kv_cache)[:,:self.heads]

    def plan(self,*,past_slots,write_slots,blocks,**kwargs):
        length = len(past_slots)+len(write_slots)
        n = (length+self.layout.block_size-1)//self.layout.block_size
        self._bind([0,len(write_slots)],[0,n],blocks[:n],[length])

    def plan_batch(self,chunks,tables,**kwargs):
        from ember.execution.prefill_attention import batch_page_metadata
        qo,kv,indices,_ = batch_page_metadata(chunks,tables,self.layout.block_size,self.graph_batch)
        lengths = [c.start+len(c.token_ids) for c in chunks]
        if self.graph_batch:
            lengths.extend([1]*(self.graph_batch-len(chunks)))
        self._bind(qo,kv,indices,lengths)


class LatentReference:
    """Unplanned decode and single-prompt prefill over the same physical slots."""
    def __init__(self,layout,slots,context):
        self.scale,self.slots,self.context = layout.scale,slots,context

    def run(self,*,query,kv_cache):
        import torch
        q,r = query
        keys,rope = kv_cache
        def gather(t,indices):
            return t[indices//t.shape[1],indices%t.shape[1]].float()
        if isinstance(self.context,tuple):
            indices,lengths = self.context
            latent = gather(keys,indices)
            dots = q.float()@latent.transpose(1,2)+r.float()@gather(rope,indices).transpose(1,2)
            future = torch.arange(indices.shape[1],device=q.device)[None,None]>=lengths[:,None,None]
            return ((dots*self.scale).masked_fill(future,-torch.inf).softmax(-1)@latent).to(q.dtype)
        indices = self.slots if self.context is None else torch.cat((self.context,self.slots))
        latent = gather(keys,indices)
        dots = q.transpose(0,1).float()@latent.T+r.transpose(0,1).float()@gather(rope,indices).T
        future = torch.ones((len(q),len(indices)),device=q.device,dtype=torch.bool).triu(len(indices)-len(q)+1)
        return ((dots*self.scale).masked_fill(future,-torch.inf).softmax(-1)@latent).transpose(0,1).to(q.dtype)
