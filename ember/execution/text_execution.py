"""Fixed task packets bound through Ember's rank-local graph and resource plans."""
from types import SimpleNamespace

import torch

from ember.bindings.binding_identity import BindingScope, identity
from ember.graphs.graph_manager import GraphManager
from ember.graphs.init_contract import InitContract, InitResource, BoundInitPlan
from ember.resources.execution_resources import ExecutionResources
from ember.resources.resource_plan import compile_plan


class _Packet:
    graph = output = None

    def __init__(self, batch, width, device):
        self.batch = batch
        self.data = torch.zeros((batch, width), device=device, dtype=torch.long)

    def pointers(self):
        return {'task': self.data.data_ptr()}


class TaskExecution:
    """One completion per pooled input, or one selected token per hybrid step."""
    mtp = mtp_key = None
    workspace_config = None
    resource_providers = ()
    weights_bound = True

    def __init__(self, config, model, description, cache=None, state=None):
        self.config, self.model, self.description = config, model, description
        self.cache, self.state = cache, state
        self.graph_kind = 'decode' if state is not None else 'prefill'
        self.batch = 1 if state is not None else config.max_batch
        self.width = config.max_context + (4 if state is not None else 1)
        self.scores = description.get('result')=='scores-v1'
        self.layout = description.get('hybrid_shapes')
        if self.layout:
            self.width += 1  # rotary position may differ from the logical position
        self.short = self.layout.get('short',0) if self.layout else 0
        if self.short:
            from .context_packet import ContextPackets
            self.packets = ContextPackets(config,self.layout)
        self.workspace_plan = compile_plan((), ())

    def prepare_resources(self, sizes):
        tp = self.description.get('hybrid_tp',{})
        scope = BindingScope(tp.get('rank',0), tp.get('width',1), 'text', 'current', tp.get('rank',0), self.config.device, identity(self.description))
        self.resources = ExecutionResources(scope)

    def _allocate(self, batch):
        if self.mtp and batch in self.mtp_prefills:
            entry = _Packet(self.mtp_prefills[batch],3,self.config.device)
            entry.batch = batch
            entry.data[:,1] = torch.arange(len(entry.data),device=entry.data.device)
            return entry
        if self.mtp and batch in self.mtp_widths:
            size = self.mtp_widths[batch]
            entry = _Packet(2*size,3,self.config.device)
            entry.batch = batch
            entry.data[1::2,1] = 1
            entry.data[::2,2] = torch.arange(size,device=entry.data.device)
            return entry
        if batch == self.mtp_key:
            entry = _Packet(2,2,self.config.device)
            entry.batch = batch
            entry.data[1,1] = 1
            return entry
        if not self.layout:
            return _Packet(batch, self.width, self.config.device)
        if self.short:
            rows, prefill, pages = self.packets.shapes[batch]
            entry = _Packet(1,self.packets.width(batch),self.config.device)
            entry.batch = batch
            meta = entry.data[0,:5*rows].view(rows,5)
            meta[:,2] = torch.arange(rows,device=meta.device)
            if not prefill:
                meta[:,3] = meta[:,2]
            return entry
        prefill = batch > self.config.max_batch
        rows = batch-self.config.max_batch if prefill else batch
        entry = _Packet(rows, self.width, self.config.device)
        entry.batch = batch
        # Seed distinct destinations before capture, even with no active requests.
        entry.data[:, 2] = torch.arange(rows, device=entry.data.device)
        if not prefill:
            entry.data[:, 3] = torch.arange(rows, device=entry.data.device)
        return entry

    def bind_execution_resources(self, entries, saved_plan=None):
        r = self.resources
        r.contract('text_task', self.description)
        for name, t in sorted(self.model.weights.items()):
            r.tensor('weight:'+name, t, owner='model', content='reload')
        if self.state is not None:
            r.tensor('rope:frequency', self.model.inv_freq, owner='model', content='reload')
            r.tensor('kv:key', self.cache.key, owner='kv-cache')
            r.tensor('kv:value', self.cache.value, owner='kv-cache')
            self.state.register_resources(r)
        for size, entry in entries.items():
            r.tensor(f'task:packet:{size}' if self.layout else 'task:packet', entry.data, owner='text-task', bucket=size)
        for provider in self.resource_providers:
            provider.register_resources(r)
        r.seal(saved_plan)

    def _resource_pointers(self):
        return self.resources.addresses()

    def pin_graph_resources(self, bucket):
        self.resources.pin_graph(bucket)

    def unpin_graph_resources(self, bucket):
        self.resources.unpin_graph(bucket)

    def close_resources(self):
        self.resources.close()

    def _forward(self, entry):
        if self.mtp and entry.batch in self.mtp_prefills:
            return self.mtp.prefill_packet(entry.data)
        if self.mtp and (entry.batch == self.mtp_key or entry.batch in self.mtp_widths):
            return self.mtp.verify_packet(entry.data)
        if self.short:
            return self.packets.forward(self,entry)
        if self.layout:
            return self.model.run_packet(entry.data,self.cache,self.state,entry.batch>self.config.max_batch,
                                         scores=self.scores)
        if self.state is not None:
            return self.model.decode(entry.data[0], self.cache, self.state)
        return self.model.forward(entry.data[:, 1:], entry.data[:, 0])

    def reset(self):
        if self.mtp:
            self.mtp.reset()
        if self.state is not None:
            self.cache.zero()
            self.state.history.zero_()
            self.state.matrix.zero_()

    def start(self, snapshot):
        c = self.config
        sizes = SimpleNamespace(sizes=(self.batch,), lookup=(0,)+(self.batch,)*self.batch)
        if self.layout:
            keys = tuple(self.layout['decode']) + tuple(c.max_batch+n for n in self.layout['prefill'])
            if self.short:
                keys = tuple(self.packets.shapes)
            if self.mtp:
                widths = self.description['mtp'].get('widths',())
                self.mtp_widths = {max(keys)+w:w for w in widths}
                if widths:
                    keys += tuple(self.mtp_widths)
                else:
                    self.mtp_key = max(keys)+1
                    keys += (self.mtp_key,)
                self.mtp_prefills = {max(keys)+n:n for n in self.description['mtp'].get('prefill',())}
                keys += tuple(self.mtp_prefills)
                self.resource_providers += (self.mtp,)
            sizes = SimpleNamespace(sizes=keys, lookup=())
        graphs = GraphManager(self.model, self.cache, max_batch=self.batch, max_context=c.max_context,
                              execution=self, decode_plan=sizes, mode=c.mode, archive=c.archive)
        graphs.archive_snapshot = snapshot
        if c.mode in ('save', 'load'):
            def prepare():
                import foundry
                with torch.cuda.stream(graphs.capture_stream):
                    foundry.preallocate_cublas_workspaces()
            contract = InitContract('text-'+c.task, 1, (
                InitResource('weights', 'stable-storage'), InitResource('workspace', 'explicit-cublas'),
                InitResource('lazy-allocations', 'driver-event-replay', ('workspace',))))
            graphs.init_plan = BoundInitPlan(contract, prepare, self.reset)
        self.reset()
        graphs.materialize(self.description)
        self.resources.publish_ready()
        self.graphs = graphs
        self.entry = graphs.entries.get(self.batch)
        self.calls = dict(decode=0, prefill=0)
        if self.mtp and self.entry is not None:
            if self.mtp_prefills:
                self.mtp.prefill = self._mtp_prefill
            if self.mtp_widths:
                self.mtp.replay_batch = self._verify_batch
                self.mtp.replay = lambda i,x,z:self._verify_batch([(0,(i,x,z))])[0]
            else:
                self.mtp.replay = self._verify_pair

    def _mtp_prefill(self, ids, slot):
        parts = []
        at = 0
        while at<len(ids):
            key,n = next((k,n) for k,n in reversed(self.mtp_prefills.items()) if n<=len(ids)-at)
            data = torch.tensor([(ids[i],i,slot) for i in range(at,at+n)],dtype=torch.long)
            # The graph pool is serial. Retain only the prompt's hidden rows.
            parts.append(self._packet(data,key).clone())
            at += n
        return torch.cat(parts)

    def _verify_batch(self, waiting):
        results = []
        at = 0
        while at<len(waiting):
            n = 1 << ((len(waiting)-at).bit_length()-1)
            key = next(k for k,v in self.mtp_widths.items() if v==n)
            rows = []
            for slot,(start,x,z) in waiting[at:at+n]:
                rows.extend(((x,start,slot),(z,start+1,slot)))
            # Graph buckets share a pool. Consume each output before replaying the next.
            results.extend(self._packet(torch.tensor(rows,dtype=torch.long),key).tolist())
            at += n
        return results

    def _verify_pair(self, start, token, proposal):
        data = torch.tensor([[token,start],[proposal,start+1]],dtype=torch.long)
        return self._packet(data,self.mtp_key).tolist()

    def _packet(self, data, key):
        if self.entry is None:
            return self._forward(SimpleNamespace(data=data.to(self.config.device), batch=key))
        entry = self.graphs.entries[key]
        entry.data.copy_(data, non_blocking=True)
        return self.graphs.replay(entry, None)

    def _select(self, scores, keys):
        # The vocabulary projection is replicated. Only rank zero draws.
        if self.description.get('hybrid_tp',{}).get('rank',0):
            return [None]*len(keys)
        if not self.draws:
            return scores.argmax(-1).tolist()
        from ember.sampling.device import sample
        greedy=(0.,0,1.,0.,{},(),None,None)
        specs=[(i,self.draws.get(k,greedy)) for i,k in enumerate(keys)]
        packed=iter(sample(scores,specs,scores.size(-1),None).tolist())
        tokens=[]
        for _,params in specs:
            token=int(next(packed))
            if params[6] is None:
                tokens.append(token)
            else:
                logprob=next(packed)
                top=[dict(token_id=int(next(packed)),logprob=next(packed)) for _ in range(params[6])]
                tokens.append((token,dict(token_id=token,logprob=logprob,top_logprobs=top)))
        return tokens

    def decode_batch(self, tasks, offsets):
        if not tasks:
            return {}
        if not self.layout:
            return {t.request_id: self.decode(t) for t in tasks}
        ids = []
        # Exact buckets avoid writes to duplicate padding slots. All results are
        # copied once after the serial graph pool has finished with each view.
        at = 0
        while at < len(tasks):
            n = 1 << ((len(tasks)-at).bit_length()-1)
            key = n
            if self.short:
                key = self.packets.select(n,max(t.position for t in tasks[at:at+n])+1)
                packet,data,pages = self.packets.allocate(key)
            else:
                packet = data = torch.zeros(n,self.width,dtype=torch.long)
            for j, t in enumerate(tasks[at:at+n]):
                k = t.request_id
                if self.state.position[k] != t.position:
                    raise ValueError('non-contiguous recurrent decode')
                values = (t.token_id, t.position, t.write_slot, self.state.live[k],
                          t.position+offsets.get(k, 0))
                if self.short:
                    self.packets.fill(pages[j],t.context_slots)
                else:
                    values += t.context_slots
                data[j, :len(values)] = torch.as_tensor(values)
            out = self._packet(packet, key)
            ids.append(out.clone() if at+n < len(tasks) else out)
            self.calls['decode'] += 1
            at += n
        values = torch.cat(ids) if len(ids)>1 else ids[0]
        result = self._select(values,[t.request_id for t in tasks]) if self.scores else values.tolist()
        for t in tasks:
            self.state.position[t.request_id] += 1
        return {t.request_id: token for t, token in zip(tasks, result, strict=True)}

    def prefill(self, chunk):
        key = chunk.request_id
        if not self.layout:
            def tensor(v):
                return torch.tensor(v, device=self.config.device, dtype=torch.long)
            out = self.model.forward_chunk(key, tensor(chunk.token_ids), tensor(chunk.write_slots),
                                           tensor(chunk.past_slots), self.cache, self.state)
            return int(out.argmax()) if chunk.sample else None
        if self.state.position[key] != chunk.start:
            raise ValueError('non-contiguous recurrent prefill')
        at = 0
        while at < len(chunk.token_ids):
            left = len(chunk.token_ids)-at
            n = min(self.layout['max_chunk'], 1 << (left.bit_length()-1))
            end = at+n
            bucket = self.config.max_batch+n if n>1 else 1
            if self.short:
                bucket = self.packets.select(bucket,chunk.start+end)
                packet,data,pages = self.packets.allocate(bucket)
            else:
                packet = data = torch.zeros(n,self.width,dtype=torch.long)
            data[:, 0] = torch.as_tensor(chunk.token_ids[at:end])
            data[:, 1] = data[:, 4] = torch.arange(chunk.start+at, chunk.start+end)
            data[:, 2] = torch.as_tensor(chunk.write_slots[at:end])
            data[:, 3] = self.state.live[key]
            slots = chunk.past_slots+chunk.write_slots[:end]
            if self.short:
                self.packets.fill(pages[0],slots)
            else:
                data[-1, 5:5+len(slots)] = torch.as_tensor(slots)
            token = self._packet(packet,bucket)
            self.calls['prefill'] += 1
            at = end
        self.state.position[key] += at
        if chunk.sample:
            return self._select(token,[key])[0] if self.scores else token.item()
        return None

    def run(self, data):
        if self.entry is None:
            return self._forward(SimpleNamespace(data=data.to(self.config.device)))
        self.entry.data.copy_(data, non_blocking=True)
        return self.graphs.replay(self.entry, None)

    def pool(self, rows):
        n = len(rows)
        # Eager packs just the live rectangle, persisted graphs use the saved shape.
        shape = (self.batch, self.width) if self.entry else (n, 1+max(map(len, rows)))
        data = torch.zeros(shape, dtype=torch.long)
        for i, ids in enumerate(rows):
            data[i, 0] = len(ids)-1
            data[i, 1:len(ids)+1] = torch.as_tensor(ids)
        return self.run(data)[:n].tolist()

    def decode(self, task):
        key = task.request_id
        if self.state.position[key] != task.position:
            raise ValueError('non-contiguous recurrent decode')
        data = torch.zeros(1, self.width, dtype=torch.long)
        values = (task.token_id, task.position, task.write_slot, self.state.live[key])+task.context_slots
        data[0, :len(values)] = torch.as_tensor(values)
        token = self.run(data).item()
        self.state.position[key] += 1
        return token
