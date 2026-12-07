"""Whole non-sampling prefill graphs in the existing Foundry archive lifecycle."""
from dataclasses import dataclass
import torch

from .prefill_attention import PagedChunkAttention
from .scheduler import ChunkPlan
from .workspace_plan import qualified_backend_files


def graph_shapes(config):
    chunk,capacity = config.prefill_chunk_size,config.prefill_chunk_size+config.max_batch
    shapes=((chunk,1),(capacity,2))
    if config.coalesce_prefill:
        shapes+=tuple((chunk*batch,batch) for batch in range(2,min(4,config.max_batch)+1)
                      if (chunk*batch,batch) not in shapes)
    if config.prefill_tail_graphs:
        shapes+=tuple((config.block_size*batch,batch) for batch in (1,2,4,5)
                      if batch<=config.max_batch and config.block_size*batch<=capacity)
    return shapes


def graph_key(chunks, shapes):
    if any(c.sample for c in chunks):
        return None
    key = sum(len(c.token_ids) for c in chunks),len(chunks)
    if key not in shapes:
        return None
    # Auto selects FA2 when every query is <=64 rows. A graph must retain
    # the backend selected for its seed, even for a different ragged split.
    fa2=max(len(c.token_ids) for c in chunks)<=64
    return key if fa2==((key[0]+key[1]-1)//key[1]<=64) else None


@dataclass
class PrefillGraphEntry:
    name: str
    shape: tuple
    attention: object
    chunks: tuple
    tables: tuple
    graph: object = None
    replays: int = 0


class PrefillGraphs:
    def __init__(self, prefill, overlap, mode):
        if not qualified_backend_files() or torch.cuda.get_device_capability() != (9,0):
            raise ValueError('prefill graphs require the audited H20 backend')
        self.prefill,self.overlap = prefill,overlap
        self.shapes = graph_shapes(prefill.config)
        self.pool = torch.cuda.graph_pool_handle() if mode=='save' else None
        self.entries,self.by_shape,self.next_slot = [],{},{}
        self.replays = self.tokens = 0
        for rows,batch in self.shapes:
            entries=[]
            for slot in range(2):
                attention = PagedChunkAttention(workspace=overlap.workspace,step_resources=overlap.step,graph_options=dict(
                    use_cuda_graph=True,max_total_num_rows=rows,
                    qo_indptr_buf=torch.empty(batch+1,dtype=torch.int32,device='cuda'),
                    paged_kv_indptr_buf=torch.empty(batch+1,dtype=torch.int32,device='cuda'),
                    paged_kv_indices_buf=torch.empty(batch*((prefill.config.max_context+prefill.config.block_size-1)//prefill.config.block_size),dtype=torch.int32,device='cuda'),
                    paged_kv_last_page_len_buf=torch.empty(batch,dtype=torch.int32,device='cuda')))
                chunks,tables=self.seed(rows,batch)
                index=(prefill.config.max_batch-1).bit_length()+1+len(self.entries)
                entry=PrefillGraphEntry(f'graph_{index}_prefill_{rows}_{batch}_{slot}',(rows,batch),attention,chunks,tables)
                self.plan(entry,chunks,tables)
                backend='fa2' if (rows+batch-1)//batch<=64 else 'fa3'
                if attention.wrapper._backend!=backend:
                    raise ValueError('prefill graphs require unchanged auto backend selection')
                layout=tuple(attention.wrapper._plan_info)
                long_chunks,long_tables=self.seed(rows,batch,long_context=True)
                self.plan(entry,long_chunks,long_tables)
                if tuple(attention.wrapper._plan_info)!=layout:
                    raise ValueError('prefill planner changed captured kernel parameters')
                self.plan(entry,chunks,tables)
                attention.graph_entry=entry
                entries.append(entry);self.entries.append(entry)
            self.by_shape[(rows,batch)]=entries
            self.next_slot[(rows,batch)]=0
        self.capture_blocks=max(2*((prefill.config.prefill_chunk_size+prefill.config.block_size-1)//prefill.config.block_size),
            max(block for e in self.entries for table in e.tables for block in table)+1)
        torch.cuda.synchronize()

    def seed(self, rows, batch, *, long_context=False):
        config=self.prefill.config
        chunks,tables,next_page=[],[],0
        for index in range(batch):
            count=rows//batch+int(index<rows%batch)
            # Exact total rows; a different split at runtime only changes the plan contents.
            start=config.max_context-count if long_context else 0
            pages=(start+count+config.block_size-1)//config.block_size
            blocks=tuple(range(next_page,next_page+pages))
            slots=tuple(range(next_page*config.block_size+start,next_page*config.block_size+start+count))
            chunks.append(ChunkPlan(str(index),start,(1,)*count,slots,(),False))
            tables.append(blocks);next_page+=pages
        return tuple(chunks),tuple(tables)

    def plan(self, entry, chunks, tables):
        p=self.prefill
        entry.attention.plan_batch(chunks,tables,page_size=p.config.block_size,
            num_qo_heads=p.model.config.num_attention_heads,num_kv_heads=p.model.config.num_key_value_heads,
            head_dim=p.model.config.head_dim,dtype=p.cache.key.dtype)

    def select(self, chunks):
        key=graph_key(chunks,self.by_shape)
        if key is None:return None
        slot=self.next_slot[key];self.next_slot[key]=1-slot
        return self.by_shape[key][slot].attention

    def register_resources(self, resources):
        o=self.overlap
        resources.contract('prefill_graphs',{'version':1,'shapes':[list(s) for s in self.shapes],
            'slots':2,'sampling':False,'attention_backend':'auto-fa2-fa3' if self.prefill.config.prefill_tail_graphs else 'fa3','pool':'private-prefill',
            'plan_layouts':{e.name:list(e.attention.wrapper._plan_info) for e in self.entries}})
        resources.tensor('prefill:workspace',o.workspace,owner='prefill-execution')
        for name,tensor in o.tensors.items():
            resources.tensor('prefill:'+name,tensor,owner='prefill-execution')
        for phase,tensor in o.step.device_packets.items():
            resources.tensor('prefill:step.'+phase,tensor,owner='prefill-execution')
        resources.tensor('prefill:tp.buffer',o.collective.buffer,owner='prefill-collective',content='external')
        resources.tensor('prefill:tp.gather',o.collective.gather_buffer,owner='prefill-collective',content='external')
        resources.handle('prefill:tp.owner',o.collective,owner='prefill-collective',
            pointers={'prefill:'+k:v for k,v in o.collective.pointers().items()})
        if o.blas is not None:
            resources.contract('prefill:blas',o.blas.contract)
            resources.handle('prefill:blas.binding',o.blas,owner='prefill-execution',
                             pointers={'prefill:blas.workspace':o.blas.tensor.data_ptr()})
        for entry in self.entries:
            for name,tensor in sorted(vars(entry.attention.wrapper).items()):
                if isinstance(tensor,torch.Tensor):
                    resources.tensor(entry.name+':'+name,tensor,owner='prefill-attention')

    def forward(self, entry):
        p=self.prefill
        tokens,positions,slots,rows,_=p.step_resources.prefill_inputs(entry.chunks,sample=False)
        # Input upload is outside capture; graph nodes retain these exact views.
        return tokens,positions,slots,rows

    def model_forward(self, entry, inputs):
        tokens,positions,slots,rows=inputs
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
        entry.graph.replay()
        entry.replays+=1
        self.replays+=1;self.tokens+=entry.shape[0]

    def pin(self, resources):
        for entry in self.entries:
            resources.pin_graph(entry.name)
            self.overlap.arena.pin_graph(entry.name,self.overlap.tensors)
            self.overlap.step.device.pin_graph(entry.name,('prefill',))

    def close(self, resources):
        for entry in self.entries:
            if entry.graph is not None:
                entry.graph.reset();entry.graph=None
                resources.unpin_graph(entry.name)
                self.overlap.arena.unpin_graph(entry.name)
                self.overlap.step.device.unpin_graph(entry.name)

    def report(self):
        by_shape={}
        for entry in self.entries:
            key=f'{entry.shape[0]}x{entry.shape[1]}'
            by_shape[key]=by_shape.get(key,0)+entry.replays
        return {'graphs':len(self.entries),'replays':self.replays,'tokens':self.tokens,'by_shape':by_shape}
