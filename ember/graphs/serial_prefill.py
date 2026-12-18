"""Single-stream graph binding for paged prefill without a private step arena."""
import torch
from .prefill_graphs import PrefillGraphs, PrefillGraphEntry
from ember.scheduling.scheduler import ChunkPlan


class SerialPrefillGraphs(PrefillGraphs):
    """Only hidden states are captured. Page tables and projection rows stay dynamic."""
    def __init__(self,prefill,workspace,shapes,pool):
        self.prefill,self.pool = prefill,pool
        self.entries,self.by_shape = [],{}
        self.replays = self.tokens = self.layout_misses = self.padded = 0
        self.planners = {}
        self.page_size = prefill.config.block_size
        c = prefill.config
        pages = (c.max_context+c.block_size-1)//c.block_size
        device = workspace.device
        self.packet = torch.empty(3,max(rows for rows,_ in shapes),device=device,dtype=torch.long)
        def ints(n):
            return torch.empty(n,device=device,dtype=torch.int32)
        for i,(rows,n) in enumerate(shapes,len(c.decode_plan.sizes)):
            if n not in self.planners:
                buffers = dict(qo_indptr=ints(n+1),kv_indptr=ints(n+1),
                               kv_indices=ints(n*pages),kv_len_arr=ints(n))
                self.planners[n] = prefill.cache.prefill_plan(workspace,graph_batch=n,buffers=buffers)
            attention = self.planners[n]
            chunks,tables = self.seed(rows,n,first_page=1)
            entry = PrefillGraphEntry(f'graph_{i}_prefill_{rows}_{n}_serial',(rows,n),
                                      attention,chunks,tables,mixed=True)
            self.plan(entry,chunks,tables)
            entry.layout = attention.graph_layout()
            self.entries.append(entry)
            self.by_shape[entry.shape] = entry
        self.capture_blocks = max(t[-1] for e in self.entries for t in e.tables)+1
        prefill.stream.wait_stream(torch.cuda.current_stream())

    def register_resources(self,resources):
        resources.contract('serial_prefill',dict(version=1,output='hidden-before-sampling',
            plans={e.name:list(e.layout) for e in self.entries}))
        resources.tensor('prefill:packet',self.packet,owner='prefill-execution')
        for n,planner in self.planners.items():
            for key,t in planner.graph_buffers().items():
                resources.tensor(f'prefill:{n}:{key}',t,owner='prefill-attention')

    def plan(self,entry,chunks,tables):
        entry.attention.plan_batch(chunks,tables)

    def forward(self,entry,chunks=None):
        tokens,positions,slots = [],[],[]
        for c in chunks or entry.chunks:
            tokens.extend(c.token_ids)
            positions.extend(range(c.start,c.start+len(c.token_ids)))
            slots.extend(c.write_slots)
        packet = self.packet[:,:entry.shape[0]]
        packet.copy_(torch.tensor((tokens,positions,slots),dtype=torch.long),non_blocking=True)
        return (*packet.unbind(),None)

    def select(self,chunks):
        total = sum(len(c.token_ids) for c in chunks)
        for (rows,n),entry in self.by_shape.items():
            if rows==total and len(chunks)<=n:
                return entry,0
            if total<rows<=total+self.page_size and len(chunks)<n:
                return entry,rows-total
        return None

    def execute(self,selection,chunks,tables):
        entry,pad = selection
        if pad:
            # One independent suffix uses only the reserved page, never a
            # request's last (possibly shared) page. Each writer owns a slot.
            dummy = ChunkPlan('',0,(0,)*pad,tuple(range(pad)),(),False)
            chunks,tables = (*chunks,dummy),(*tables,(0,))
        self.plan(entry,chunks,tables)
        if entry.attention.graph_layout()!=entry.layout:
            self.layout_misses += 1
            return None
        self.forward(entry,chunks)
        entry.graph.replay()
        entry.replays += 1
        self.replays += 1
        self.tokens += entry.shape[0]-pad
        self.padded += pad
        return entry.output[:-pad] if pad else entry.output

    def pin(self,resources):
        for e in self.entries:
            resources.pin_graph(e.name)

    def close(self,resources):
        for e in self.entries:
            if e.graph is not None:
                e.graph.reset()
                e.graph = e.output = None
                resources.unpin_graph(e.name)

    def report(self):
        return dict(graphs=len(self.entries),replays=self.replays,tokens=self.tokens,
                    by_shape={f'{r}x{n}':e.replays for (r,n),e in self.by_shape.items()},
                    layout_misses=self.layout_misses,padded=self.padded)
