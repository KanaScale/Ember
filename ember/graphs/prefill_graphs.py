"""Non-sampling prefill and mixed backbone graphs in the Foundry archive."""
from dataclasses import dataclass
import torch

from ember.execution.prefill_attention import PagedChunkAttention
from ember.scheduling.scheduler import ChunkPlan
from ember.resources.workspace_plan import qualified_backend_files


from ember.execution.prefill_shapes import graph_shapes, graph_key
from ember.execution import mixed_buckets as buckets


@dataclass
class PrefillGraphEntry:
    name: str
    shape: tuple
    attention: object
    chunks: tuple
    tables: tuple
    graph: object = None
    replays: int = 0
    mixed: bool = False
    output: object = None
    layout: tuple = ()
    buffers: dict = None
    bucket: str = ''
    row_padding: int = 0
    request_padding: int = 0

    def bind_mixed(self, shape):
        # Eager FA2 chooses the Q tile from the average query length. Its graph
        # planner uses the maximum possible ragged length and changes numerics.
        # Keep the eager plan, including split-KV, and bind just the four arrays
        # whose device addresses change on each fresh plan.
        w=self.attention.wrapper
        if shape!=self.shape or w._backend!='fa2' or tuple(w._plan_info)!=self.layout:
            return None
        for name,fixed in self.buffers.items():
            current=getattr(w,name)
            fixed[:current.numel()].copy_(current)
            setattr(w,name,fixed)
        return self


class PrefillGraphs:
    def __init__(self, prefill, overlap, mode, *, saved_layouts=None, private_prefill=False):
        if not qualified_backend_files() or torch.cuda.get_device_capability() != (9,0):
            raise ValueError('prefill graphs require the audited H20 backend')
        self.prefill,self.overlap = prefill,overlap
        self.shapes = graph_shapes(prefill.config)
        verify = prefill.config.verification_shapes
        self.verification = {}
        if saved_layouts is not None and (mode != 'load' or len(saved_layouts) != 2 * len(self.shapes)+len(verify)):
            raise ValueError('saved prefill layouts require the complete LOAD slot set')
        self.shared_pool = prefill.config.memory_isolation != 'graphs'
        self.pool = torch.cuda.graph_pool_handle() if mode=='save' and self.shared_pool else None
        self.entries,self.by_shape,self.next_slot = [],{},{}
        self.first_index = len(prefill.config.decode_plan.sizes)
        self.replays = self.tokens = 0
        self.mixed_pair=[]
        self.row_buckets={}
        self.routes=None
        self.large_pair=[]
        self.large_slot=0
        self.audit=[]
        for i,(rows,batch) in enumerate(self.shapes+verify):
            # Verification is synchronous, one slot suffices. Keep these
            # hidden-state outputs separate from KV-only prefill graphs.
            verification = i>=len(self.shapes)
            entries=[]
            for slot in range(1 if verification else 2):
                attention = PagedChunkAttention(workspace=overlap.workspace,step_resources=overlap.step,
                    groups=prefill.cache.groups, fa3_config=prefill.attention.fa3_config, graph_shape=(rows, batch),
                    graph_options=None if prefill.attention.fa3_config is not None else dict(
                    use_cuda_graph=True,max_total_num_rows=rows,
                    qo_indptr_buf=torch.empty(batch+1,dtype=torch.int32,device='cuda'),
                    paged_kv_indptr_buf=torch.empty(batch+1,dtype=torch.int32,device='cuda'),
                    paged_kv_indices_buf=torch.empty(batch*((prefill.config.max_context+prefill.config.block_size-1)//prefill.config.block_size),dtype=torch.int32,device='cuda'),
                    paged_kv_last_page_len_buf=torch.empty(batch,dtype=torch.int32,device='cuda')))
                chunks,tables=self.seed(rows,batch)
                index=self.first_index+len(self.entries)
                entry=PrefillGraphEntry(f'graph_{index}_prefill_{rows}_{batch}_{slot}',(rows,batch),attention,chunks,tables)
                entry.mixed = verification
                self._bind_slot(entry, saved_layouts)
                attention.graph_entry=entry
                entries.append(entry);self.entries.append(entry)
            if verification:
                self.verification[rows,batch]=entry.attention
                continue
            self.by_shape[(rows,batch)]=entries
            self.next_slot[(rows,batch)]=0
        if prefill.config.mixed_backbone:
            self.prepare_mixed()
        if prefill.config.mixed_backbone in ('buckets-v1','buckets-v2'):
            self.prepare_buckets()
        self.capture_blocks=max(2*((prefill.config.prefill_chunk_size+prefill.config.block_size-1)//prefill.config.block_size),
            max(block for e in self.entries for table in e.tables for block in table)+1)
        if private_prefill:
            # The planner owns only the current stream and its own integer storage.
            torch.cuda.current_stream().synchronize()
        else:
            torch.cuda.synchronize()

    def _bind_slot(self, entry, saved_layouts):
        # Always create the process-local module and device plan. SAVE established
        # that extending context to the limit leaves the captured arguments fixed.
        rows, batch = entry.shape
        self.plan(entry, entry.chunks, entry.tables)
        wrapper = entry.attention.wrapper
        if wrapper._backend == 'vllm-fa3':
            if saved_layouts is not None and saved_layouts.get(entry.name) != list(wrapper._plan_info):
                raise ValueError('FA3 page table geometry differs from SAVE')
            return
        # BF16 queries with E4M3 KV use the FA2 planner even for long chunks.
        backend = 'fa2' if (self.prefill.cache.key.dtype==torch.float8_e4m3fn
                            or (rows + batch - 1) // batch <= 64) else 'fa3'
        if wrapper._backend != backend:
            raise ValueError('prefill graphs require unchanged auto backend selection')
        layout = list(wrapper._plan_info)
        if saved_layouts is not None:
            if saved_layouts.get(entry.name) != layout:
                raise ValueError('live prefill layout differs from SAVE')
            return
        self.plan(entry, *self.seed(rows, batch, long_context=True))
        if list(wrapper._plan_info) != layout:
            raise ValueError('prefill planner changed captured kernel parameters')
        self.plan(entry, entry.chunks, entry.tables)

    def prepare_mixed(self):
        p=self.prefill
        # Reuse the two WorkerPreparation slots, including their integer workspace.
        pair=[p.attention,PagedChunkAttention(workspace=self.overlap.workspace,step_resources=self.overlap.step)]
        chunks,tables=self.seed(62,32,mixed=True)
        for slot,attention in enumerate(pair):
            index=self.first_index+len(self.entries)
            entry=PrefillGraphEntry(f'graph_{index}_prefill_62_32_{slot}',(62,32),attention,chunks,tables,mixed=True)
            self.plan(entry,chunks,tables)
            w=attention.wrapper
            entry.layout=tuple(w._plan_info)
            max_pages=32*((p.config.max_context+p.config.block_size-1)//p.config.block_size)
            entry.buffers={key:torch.empty_like(getattr(w,key)) for key in
                           ('_qo_indptr_buf','_paged_kv_indptr_buf','_paged_kv_last_page_len_buf')}
            entry.buffers['_paged_kv_indices_buf']=w._paged_kv_indices_buf.new_empty(max_pages)
            if entry.bind_mixed(entry.shape) is None:
                raise ValueError('mixed seed requires FA2')
            self.mixed_pair.append(entry)
            self.entries.append(entry)

    def prepare_buckets(self):
        from functools import partial
        p=self.prefill
        cfg=p.model.config
        if (cfg.num_attention_heads,cfg.num_key_value_heads,cfg.head_dim)!=(16,2,128):
            raise ValueError('mixed buckets require Qwen3-32B TP4 attention geometry')
        def planner(rows,requests=0):
            def ints(n):
                return torch.empty(n,dtype=torch.int32,device='cuda')
            a=PagedChunkAttention(workspace=self.overlap.workspace,step_resources=self.overlap.step,
                request_capacity=requests,graph_options=dict(use_cuda_graph=True,max_total_num_rows=rows,
                    qo_indptr_buf=ints(33),paged_kv_indptr_buf=ints(33),
                    paged_kv_indices_buf=ints(32*((p.config.max_context+15)//16)),
                    paged_kv_last_page_len_buf=ints(32)))
            a.padded_qkv=partial(p.model.model.layers[0].self_attn.prefill_qkv_prepare,padded=True)
            return a

        def add(rows,slot,attention,backend):
            index=self.first_index+len(self.entries)
            # The 16-request seed gives FA3 a query longer than 64. Its
            # metadata carries 32 descriptors, independent of the live batch.
            chunks,tables=self.seed(rows,16 if backend=='fa3' else 32,split=backend=='fa2')
            entry=PrefillGraphEntry(f'graph_{index}_prefill_{rows}_32_{slot}',(rows,32),
                          attention,chunks,tables,mixed=True,bucket=backend)
            self.plan(entry,chunks,tables)
            if attention.wrapper._backend!=backend:
                raise ValueError('unexpected mixed attention backend')
            entry.layout=tuple(attention.wrapper._plan_info)
            self.entries.append(entry)
            return entry

        # A single fixed FA2 destination for all buckets. Execution is serial,
        # so only the much smaller input plans need two preparation slots.
        tuned=p.config.mixed_backbone=='buckets-v2'
        self.capacities=buckets.TUNED if tuned else buckets.CAPACITIES
        shared=planner(self.capacities[-1])
        self.row_buckets={n:add(n,0,shared,'fa2') for n in self.capacities}
        buckets.bind_packet(shared.wrapper,self.row_buckets.values(),self.mixed_pair)
        if tuned:
            return
        for slot in range(2):
            a=planner(2048,32)
            entry=add(2048,slot,a,'fa3')
            a.graph_entry=entry
            self.large_pair.append(entry)

    def select_large(self, chunks, rows):
        if (self.large_pair and 2048-buckets.MAX_SLACK<=rows<=2048 and rows in self.compatible_rows and len(chunks)<=32
                and any(len(c.token_ids)>64 for c in chunks)):
            entry=self.large_pair[self.large_slot]
            self.large_slot=1-self.large_slot
            return entry.attention

    def bind_mixed(self,slot,rows,batch):
        exact=self.mixed_pair[slot]
        if self.routes is not None:
            if rows==62 and batch==32:
                return exact.bind_mixed((rows,batch))
            if rows>=len(self.routes) or not 2<=batch<=32:
                return None
            entry=self.routes[rows]
            if entry is None:
                return None
            a=exact.attention
            plan=a.wrapper._plan_info
            if (a.wrapper._backend=='fa2' and len(plan)==15 and not plan[13] and plan[14]
                    and plan[3]==entry.layout[3]):
                return buckets.prepare_plan(a,entry,batch)
            return None
        match=exact.bind_mixed((rows,batch))
        if match or not self.row_buckets or rows not in self.compatible_rows:
            return match
        a=exact.attention
        if a.wrapper._backend=='fa2':
            capacity=buckets.bucket(rows,batch,a.wrapper._plan_info)
            if capacity is not None:
                return buckets.prepare_plan(a,self.row_buckets[capacity],batch)

    def seed(self, rows, batch, *, long_context=False, mixed=False,split=False,first_page=0):
        config=self.prefill.config
        chunks,tables,next_page=[],[],first_page
        for index in range(batch):
            count=rows//batch+int(index<rows%batch)
            # Exact total rows; a different split at runtime only changes the plan contents.
            start=config.max_context-count if long_context else 0
            if split:
                start=256
            if mixed:
                # Reproduce the measured 76-CTA, tile-16 split-KV layout with
                # short diagnostic contexts. Page numbers and lengths stay dynamic.
                start,count=(256,1) if index<30 else (0,16)
            pages=(start+count+config.block_size-1)//config.block_size
            blocks=tuple(range(next_page,next_page+pages))
            slots=tuple(range(next_page*config.block_size+start,next_page*config.block_size+start+count))
            chunks.append(ChunkPlan(str(index),start,(1,)*count,slots,(),False))
            tables.append(blocks);next_page+=pages
        return tuple(chunks),tuple(tables)

    def plan(self, entry, chunks, tables):
        p=self.prefill
        if entry.bucket=='fa2':
            entry.attention.wrapper._max_total_num_rows=entry.shape[0]
        entry.attention.plan_batch(chunks,tables,page_size=p.config.block_size,
            num_qo_heads=p.model.config.num_attention_heads,num_kv_heads=p.model.config.num_key_value_heads,
            head_dim=p.model.config.head_dim,dtype=p.cache.key.dtype)

        if entry.bucket=='fa2':
            buckets.capture_layout(entry.attention.wrapper,entry.shape[0])
            if entry.layout:
                # Warmup and SAVE must use the live split order too. At 257
                # rows one request spans two eager tiles but one native graph tile.
                a=self.mixed_pair[0].attention
                a.plan_batch(chunks,tables,page_size=p.config.block_size,
                    num_qo_heads=p.model.config.num_attention_heads,num_kv_heads=p.model.config.num_key_value_heads,
                    head_dim=p.model.config.head_dim,dtype=p.cache.key.dtype)
                if (buckets.bucket(entry.shape[0],len(chunks),a.wrapper._plan_info,self.capacities)!=entry.shape[0]
                        or buckets.prepare_plan(a,entry,len(chunks)) is None):
                    raise ValueError('FA2 mixed seed cannot use its live layout')
                buckets.upload_plan(a,entry)
        if entry.bucket and entry.layout and tuple(entry.attention.wrapper._plan_info)!=entry.layout:
            raise ValueError('mixed capture seed plan changed')
        if entry.buffers and entry.bind_mixed(entry.shape) is None:
            raise ValueError('mixed seed no longer matches captured plan')

    def select(self, chunks):
        key=graph_key(chunks,self.by_shape)
        if key is None:return None
        slot=self.next_slot[key];self.next_slot[key]=1-slot
        return self.by_shape[key][slot].attention

    def register_resources(self, resources):
        o=self.overlap
        if self.verification:
            resources.contract('verification_graphs',dict(version=1,slots=1,
                shapes=list(map(list,self.verification)),output='final-norm-before-projection'))
        if self.prefill.config.mixed_backbone:
            resources.contract('mixed_backbone',{'version':2,'shape':self.prefill.config.mixed_backbone,
                'attention':'eager-fa2-exact-layout',
                'slots':2,'output':'final-norm-before-row-selection','lifetime':'until-next-prefill'})
        if self.row_buckets:
            resources.contract('mixed_buckets',{'version':3,'row_capacity':list(self.row_buckets),
                'slack':buckets.MAX_SLACK,'fa2':'packed-split-plan-up-to-32-requests',
                'fa3':[2048,32] if self.large_pair else [],'slot_zero':'skip-kv-store','output':'dynamic-sampling-rows'})
        resources.contract('prefill_graphs',{'version':1,'shapes':[list(s) for s in self.shapes],
            'slots':2,'sampling':False,'attention_backend':('vllm-fa3' if self.prefill.attention.fa3_config is not None
                else 'fa2' if self.prefill.cache.key.dtype==torch.float8_e4m3fn
                else 'auto-fa2-fa3' if self.prefill.config.prefill_tail_graphs else 'fa3'),
            'pool':'private-prefill' if self.shared_pool else 'per-graph-pool',
            'plan_layouts':{e.name:list(e.layout or e.attention.wrapper._plan_info) for e in self.entries}})
        resources.tensor('prefill:workspace',o.workspace,owner='prefill-execution')
        if self.prefill.config.memory_isolation == 'blas':
            resources.tensor('prefill:blas',o.blas.tensor,owner='prefill-execution')
        for name,tensor in o.tensors.items():
            resources.tensor('prefill:'+name,tensor,owner='prefill-execution')
        for phase,tensor in o.step.device_packets.items():
            resources.tensor('prefill:step.'+phase,tensor,owner='prefill-execution')
        resources.tensor('prefill:tp.buffer',o.collective.buffer,owner='prefill-collective',content='external')
        if o.collective.gather_buffer is not None:
            resources.tensor('prefill:tp.gather',o.collective.gather_buffer,owner='prefill-collective',content='external')
        resources.handle('prefill:tp.owner',o.collective,owner='prefill-collective',
            pointers={'prefill:'+k:v for k,v in o.collective.pointers().items()})
        if o.blas is not None:
            resources.contract('prefill:blas',o.blas.contract)
            resources.handle('prefill:blas.binding',o.blas,owner='prefill-execution',
                             pointers={'prefill:blas.workspace':o.blas.tensor.data_ptr()})
        for entry in self.entries:
            wrapper = entry.attention.wrapper
            if self.prefill.cache.groups:
                for i,w in enumerate(wrapper.planners[1:],1):
                    resources.tensor(entry.name+f':group{i}.int',w._int_workspace_buffer,owner='prefill-attention')
                wrapper = wrapper.planners[0]
            for name,tensor in sorted(vars(wrapper).items()):
                if isinstance(tensor,torch.Tensor):
                    resources.tensor(entry.name+':'+name,tensor,owner='prefill-attention')

    def forward(self, entry):
        p=self.prefill
        tokens,positions,slots,rows,_=p.step_resources.prefill_inputs(entry.chunks,sample=False)
        # Input upload is outside capture; graph nodes retain these exact views.
        return tokens,positions,slots,rows

    def model_forward(self, entry, inputs):
        tokens,positions,slots,rows=inputs
        if entry.mixed:
            p=self.prefill
            return p.model.model.prefill_chunk(tokens,slots,slots[:0],p.cache,entry.attention,positions=positions)
        self.prefill.model.prefill_batch(tokens,positions,slots,self.prefill.cache,entry.attention,rows,greedy=True)
        return tokens  # Stable retained input is the archive's output descriptor.

    def warmup(self):
        p=self.prefill
        with torch.cuda.stream(p.stream),torch.inference_mode(),p.output_scope():
            with p.cache.diagnostic_blocks(range(self.capture_blocks)):
                for entry in self.entries:
                    self.plan(entry,entry.chunks,entry.tables)
                    self.model_forward(entry,self.forward(entry))
        torch.cuda.synchronize()

    def replay(self, attention):
        entry=attention.graph_entry
        if entry.bucket:
            rows,batch=attention.live_shape
            entry.row_padding+=entry.shape[0]-rows
            entry.request_padding+=entry.shape[1]-batch
            if entry.bucket=='fa2':
                buckets.upload_plan(attention,entry)
        entry.graph.replay()
        entry.replays+=1
        self.replays+=1;self.tokens+=rows if entry.bucket else entry.shape[0]
        return entry.output

    def audit_replay(self, attention):
        """Diagnostic only. Compare both paths inside one process on identical KV."""
        hidden=PrefillGraphs.replay(self,attention)
        entry=attention.graph_entry
        if not entry.mixed:
            return hidden
        n=attention.live_shape[0] if entry.bucket else entry.shape[0]
        actual=hidden[:n].clone()
        p=self.prefill
        views=p.step_resources.device_views['prefill']
        tokens,positions,slots=(views[k][:n] for k in ('tokens','positions','slots'))
        # Causal append overwrites just this step's private destinations.
        expected=p.model.model.prefill_chunk(tokens,slots,slots[:0],p.cache,attention,positions=positions)
        self.audit.append([n,entry.shape[0],int((actual!=expected).sum().item()),
                           float((actual.float()-expected.float()).abs().max().item())])
        return actual

    def pin(self, resources):
        for entry in self.entries:
            resources.pin_graph(entry.name)
            self.overlap.arena.pin_graph(entry.name,self.overlap.tensors)
            self.overlap.step.device.pin_graph(entry.name,('prefill',))

    def close(self, resources):
        for entry in self.entries:
            if entry.graph is not None:
                entry.graph.reset();entry.graph=None
                entry.output=None
                resources.unpin_graph(entry.name)
                self.overlap.arena.unpin_graph(entry.name)
                self.overlap.step.device.unpin_graph(entry.name)

    def report(self):
        by_shape={}
        mixed=[]
        bucket_hits={}
        for entry in self.entries:
            if entry.mixed:
                if entry.bucket:
                    key=f'{entry.shape[0]}:{entry.bucket}'
                    values=bucket_hits.setdefault(key,[0,0,0])
                    values[0]+=entry.replays
                    values[1]+=entry.row_padding
                    values[2]+=entry.request_padding
                else:
                    mixed.append(entry.replays)
                continue
            key=f'{entry.shape[0]}x{entry.shape[1]}'
            by_shape[key]=by_shape.get(key,0)+entry.replays
        return {'verification_replays':{f'{r}x{b}':a.graph_entry.replays for (r,b),a in self.verification.items()},
                'graphs':len(self.entries),'replays':self.replays,'tokens':self.tokens,'by_shape':by_shape,
                'mixed_replays':sum(mixed)+sum(v[0] for v in bucket_hits.values()),'mixed_by_slot':mixed,
                'buckets':bucket_hits,'hidden_audit':self.audit}
