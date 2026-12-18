"""Opt-in, row-isolated Qwen3.5 MTP. Scratch never aliases serving pages."""
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.cache.recurrent import RecurrentState
from .qwen3_5 import _GatedAttention, _norm


class MTP:
    @classmethod
    def load(cls, config, cfg, model, slots=1, *, slices=None):
        from safetensors import safe_open
        weights = {}
        for path in sorted(Path(config.model).glob('*.safetensors')):
            with safe_open(path, framework='pt') as f:
                for name in f.keys():
                    if name.startswith('mtp.'):
                        if slices is None:
                            value = f.get_tensor(name)
                        else:
                            from ember.weights.hybrid_slices import ranges,load_local
                            view = f.get_slice(name)
                            if config.mode!='load':
                                comm = model.collective
                                slices[name] = ranges(name,view.get_shape(),cfg,comm.rank,comm.world_size)
                            value = load_local(view,slices[name])
                        weights[name[4:]] = value.to(model.embed)
        if not weights or any(k.startswith('layers.') and not k.startswith('layers.0.') for k in weights):
            raise ValueError('expected a single Qwen3.5 MTP layer')
        return cls(model, cfg, weights, config.max_context,slots)

    def __init__(self, model, cfg, weights, limit, slots=1):
        self.model, self.w = model, weights
        self.live = {}
        self.transferred = 0
        self.correction_seconds = 0.
        device = model.embed.device
        self.capacity = slots
        self.state = RecurrentState(replace(model.plan, slots=slots, checkpoints=slots), device)
        # The last graph may verify a padding token beyond the last input.
        limit += 1
        self.pos = torch.arange(limit, device=device)
        self.slots = self.pos + 16
        tp = model.collective.world_size if model.collective else 1
        self.tile = model.collective.buffer.numel()//model.embed.size(1) if tp>1 else limit
        from ember.weights.projection import head_partition
        _,kv = head_partition(cfg['num_attention_heads'],cfg['num_key_value_heads'],tp)
        def cache(n):
            g = CacheGeometry(n, 1+(limit*slots+15)//16, 16, kv, cfg['head_dim'])
            return PagedKVStore(g, device=device, dtype=model.embed.dtype)
        self.target_cache, self.cache = cache(model.full_layers), cache(1)
        self.layer = {k[9:]:v for k,v in weights.items() if k.startswith('layers.0.')}
        self.attention = _GatedAttention(cfg, {k[10:]:v for k,v in self.layer.items()
                                              if k.startswith('self_attn.')}, 0)

    def register_resources(self, r):
        for name, weight in sorted(self.w.items()):
            r.tensor('mtp:'+name,weight,owner='model',content='reload')
        for name,t in [('positions',self.pos),('slots',self.slots)]:
            r.tensor('mtp:'+name,t,owner='model',content='reload')
        for name,cache in [('draft',self.cache),('target',self.target_cache)]:
            r.tensor('mtp:'+name+':k',cache.key,owner='kv-cache')
            r.tensor('mtp:'+name+':v',cache.value,owner='kv-cache')
        r.tensor('mtp:history',self.state.history,owner='recurrent')
        r.tensor('mtp:matrix',self.state.matrix,owner='recurrent')

    def reset(self):
        self.target_cache.zero()
        self.cache.zero()
        self.state.history.zero_()
        self.state.matrix.zero_()

    def region(self, row, start, count):
        span = slice(start,start+count)
        base = row*len(self.pos)
        return self.slots[span]+base, self.slots[:start]+base, self.pos[span], None

    def paired_region(self, rows, pos):
        base = rows[:,None]*len(self.pos)
        idx = pos.view(-1,2)
        return (idx+base+16).flatten(),self.slots[None]+base,self.pos[None,None]<=idx[:,:,None]

    def prefill_packet(self, data):
        state, model = self.state, self.model
        row = data[:1,2]
        def recur(i, op, x):
            j = model.linear_index[i]
            h,m = state.history[:,j],state.matrix[:,j]
            hist,mat = h.index_select(0,row),m.index_select(0,row)
            out = op(x,hist[0],mat[0])
            h.index_copy_(0,row,hist)
            m.index_copy_(0,row,mat)
            return out
        pos = data[:,1]
        past = self.slots+row*len(self.pos)
        return model._forward(data[:,0],pos+16+row*len(self.pos),past,self.target_cache,pos,
                              recur,self.pos[None]<=pos[:,None],return_hidden=True)

    prefill = None

    def target(self, tokens, start, verify=False, packet=None, row=0):
        if packet is None and len(tokens)>self.tile:
            parts=[]
            for i in range(0,len(tokens),self.tile):
                hidden,logits=self.target(tokens[i:i+self.tile],start+i,row=row)
                parts.append(hidden)
            return torch.cat(parts),logits
        state, model = self.state, self.model
        def recur(i, op, x):
            j = model.linear_index[i]
            h, m = state.history[:,j], state.matrix[:,j]
            if paired:
                return op.pairs(x,h,m,rows,backup)
            if verify:
                return op(x,h[row],m[row],checkpoint=(h[row+self.capacity],m[row+self.capacity]))
            return op(x,h[row],m[row])
        paired = packet is not None and packet.size(1)==3
        if packet is None:
            inputs = torch.tensor(tokens,device=self.pos.device)
            slots,past,pos,mask = self.region(row,start,len(tokens))
        elif paired:
            inputs,pos = packet[:,0],packet[:,1]
            rows = packet[::2,2]
            backup = rows+self.capacity
            slots,past,mask = self.paired_region(rows,pos)
        else:
            inputs, pos = packet[:,0], packet[:,1]
            slots, past, mask = pos+16, self.slots, self.pos[None] <= pos[:,None]
        hidden = model._forward(inputs,slots,past,self.target_cache,pos,recur,mask,return_hidden=True)
        logits = F.linear(_norm(hidden if verify else hidden[-1:],model.final,model.eps), model.head)
        return hidden, logits

    def propose(self, hidden, shifted, start, positions=None, row=0, rows=None, select=None):
        m, w, layer = self.model, self.w, self.layer
        if positions is None and len(hidden)>self.tile:
            for i in range(0,len(hidden),self.tile):
                logits=self.propose(hidden[i:i+self.tile],shifted[i:i+self.tile],start+i,row=row)
            return logits
        if positions is None:
            slots,past,positions,mask = self.region(row,start,len(hidden))
            shifted = torch.tensor(shifted,device=self.pos.device)
        elif rows is not None:
            slots,past,mask = self.paired_region(rows,positions)
        else:
            slots, past, mask = positions+16, self.slots, self.pos[None] <= positions[:,None]
        emb = F.embedding(shifted,m.embed)
        pair = torch.cat((_norm(emb,w['pre_fc_norm_embedding.weight'],m.eps),
                          _norm(hidden,w['pre_fc_norm_hidden.weight'],m.eps)), -1)
        x = F.linear(pair,w['fc.weight'])
        angles = (positions[:,None]*m.inv_freq).repeat(1,2)[:,None]
        rope = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        update = self.attention(_norm(x,layer['input_layernorm.weight'],m.eps),
                               rope,slots,past,self.cache,mask)
        x = x + (m.collective.all_reduce(update) if m.collective else update)
        if select is not None:
            x = x.index_select(0,select)
        elif mask is None:
            x = x[-1]
        y = _norm(x,layer['post_attention_layernorm.weight'],m.eps)
        update = F.linear(F.silu(F.linear(y,layer['mlp.gate_proj.weight'])) *
                         F.linear(y,layer['mlp.up_proj.weight']),layer['mlp.down_proj.weight'])
        x = x + (m.collective.all_reduce(update) if m.collective else update)
        return F.linear(_norm(x,w['norm.weight'],m.eps),m.head)

    def verify_packet(self, data):
        # Compute the next proposal after both possible prefix lengths. When
        # rejected, row 1 is masked from row 0 and overwritten at the next step.
        hidden, logits = self.target(None,None,True,packet=data)
        chosen = logits.argmax(-1)
        if data.size(1)==3:
            rows = data[::2,2]
            accept = (chosen[::2]==data[1::2,0]).long()
            select = torch.arange(len(rows),device=data.device)*2+accept
            # Only project the hidden state that produced the selected token.
            draft = self.propose(hidden,chosen,None,positions=data[:,1],rows=rows,
                                 select=select).argmax(-1)
            return torch.cat((chosen.view(-1,2),draft[:,None]),dim=1)
        next_logits = self.propose(hidden,chosen,None,positions=data[:,1])
        accept = (chosen[0]==data[1,0]).long().view(1)
        draft = next_logits.index_select(0,accept).argmax(-1)
        return torch.cat((chosen,draft))

    replay = None

    def start(self, key, job):
        self.state.acquire(key)
        body = job.body
        steps = self.steps(job.rows[0],body['limit'],body['mtp'],body['sink'],
                           job.future.cancelled,self.state.live[key])
        self.live[key] = (steps, None)

    def release(self, key):
        steps, _ = self.live.pop(key)
        steps.close()
        self.state.release(key)

    def replay_batch(self, waiting):
        return [self.replay(*p) for _,p in waiting]

    def advance(self):
        # One suspension per target call. No graph-owned output survives a yield.
        done = {}
        waiting = [(self.state.live[k],p) for k,(_,p) in self.live.items() if p is not None]
        results = iter(self.replay_batch(waiting) if waiting else ())
        for key,(steps,packet) in tuple(self.live.items()):
            result = next(results) if packet is not None else None
            try:
                self.live[key] = steps, steps.send(result)
            except StopIteration as stop:
                done[key] = stop.value
                self.release(key)
        return done

    @torch.inference_mode()
    def generate(self, ids, limit, sampler, sink=None, cancelled=lambda:False):
        self.state.acquire(None)
        try:
            steps = self.steps(ids,limit,sampler,sink,cancelled)
            result = None
            while True:
                try:
                    packet = steps.send(result)
                except StopIteration as stop:
                    return stop.value
                result = self.replay(*packet) if packet is not None else None
        finally:
            self.state.release(None)

    def steps(self, ids, limit, sampler, sink, cancelled, row=0):
        output = []
        stats = dict(source='mtp',proposed=0,accepted=0,rollbacks=0)
        if sampler.temp:
            if self.pos.is_cuda:
                from ember.scheduling.mtp_sampling import probabilities, draw, correct
            else:
                from ember.scheduling.rejection import distribution, draw, correct
        def sample(logits):
            if sampler.temp:
                if logits.is_cuda:
                    return draw(probabilities(logits,sampler),sampler.rng)
                return draw(distribution(logits.float().cpu().numpy(),sampler),sampler.rng)
            return int(logits.argmax())
        def emit(token):
            output.append(token)
            if sink is not None:
                sink.put(output.copy())
            return token in sampler.eos or len(output)==limit or cancelled()

        # At loop entry the target has consumed everything except the last
        # emitted token. The draft consumes the same prefix shifted by one.
        if self.prefill:
            hidden = self.prefill(ids,row)
            logits = F.linear(_norm(hidden[-1:],self.model.final,self.model.eps),self.model.head)
        else:
            hidden, logits = self.target(ids,0,row=row)
        pending = sample(logits[-1])
        shifted = (*ids[1:],pending)
        end = len(ids)
        done = emit(pending)
        if not done and not sampler.temp and self.replay is not None:
            z = int(self.propose(hidden,shifted,0,row=row).argmax())
            while not done:
                final = len(output)+1 == limit
                first,bonus,next_z = yield (end,pending,z)
                if not final:
                    stats['proposed'] += 1
                if first==z and not final:
                    stats['accepted'] += 1
                    done = emit(first) or emit(bonus)
                    pending, end = bonus, end+2
                else:
                    if not final:
                        self.state._copy(row,row+self.capacity)
                        stats['rollbacks'] += 1
                    done = emit(first)
                    pending, end = first, end+1
                z = next_z
        elif not done:
            while len(output)<limit:
                yield None
                if limit-len(output)==1:
                    _, logits = self.target([pending],end,row=row)
                    emit(sample(logits[-1]))
                    break
                draft = self.propose(hidden,shifted,end-len(hidden),row=row)
                if sampler.temp:
                    q = (probabilities(draft,sampler) if draft.is_cuda else
                         distribution(draft.float().numpy(),sampler))
                    z = draw(q,sampler.rng)
                else:
                    z = int(draft.argmax())
                hidden, logits = self.target([pending,z],end,verify=True,row=row)
                stats['proposed'] += 1
                if sampler.temp:
                    from time import perf_counter
                    started = perf_counter()
                    values = (correct(z,logits,q,sampler) if logits.is_cuda else
                              correct([z],logits.float().numpy(),[q],sampler))
                    self.correction_seconds += perf_counter()-started
                else:
                    first, bonus = logits.argmax(-1).tolist()
                    values = [z,bonus] if z==first else [first]
                if len(values)==1:
                    # Reject z. Restore all linear layers after pending and
                    # exclude the second attention slot from future reads.
                    self.state._copy(row,row+self.capacity)
                    hidden = hidden[:1]
                    stats['rollbacks'] += 1
                else:
                    stats['accepted'] += 1
                end += len(values)
                shifted = values
                pending = values[-1]
                if any(emit(token) for token in values):
                    break
        return dict(token_ids=output,speculation=stats,
                    finish_reason='stop' if output[-1] in sampler.eos else 'length')
