"""Speculative decoding. Draft KV is independent of target page ownership."""
from hashlib import file_digest
from pathlib import Path

from ember.scheduling.scheduler import ChunkPlan, StepPlan, TokenTask


def lookup(prefix, limit, window=8):
    # Longest matching suffix, most recent previous occurrence first.
    for size in range(min(window,len(prefix)-1),0,-1):
        for start in range(len(prefix)-size-1,-1,-1):
            if prefix[start:start+size] == prefix[-size:]:
                return prefix[start+size:start+size+limit]
    return ()


def accepted(proposed, verified):
    for i,token in enumerate(proposed):
        if token != verified[i]:
            return verified[:i+1]
    return verified


def tokenizer_hash(directory):
    with (Path(directory)/'tokenizer.json').open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


class DraftModel:
    """Optional independently loaded small dense model. Only its weights are shared."""
    def __init__(self, directory, *, device='cpu'):
        import torch
        from ember.models.qwen3 import load_qwen3
        self.digest = tokenizer_hash(directory)
        self.model = load_qwen3(directory,device=device,dtype=torch.bfloat16)
        self.device = device

    def bind(self, engine, capacity):
        if self.digest != tokenizer_hash(engine.config.model):
            raise ValueError('incompatible draft tokenizer')
        if self.model.config.vocab_size != engine.identity['model']['vocab_size']:
            raise ValueError('draft vocabulary differs from target')
        return DraftSession(self,capacity)


class DraftSession:
    def __init__(self,draft,capacity):
        import torch
        from ember.cache.kv_cache import CacheGeometry, PagedKVStore
        self.draft = draft
        c = draft.model.config
        shape = CacheGeometry(c.num_hidden_layers,1+(capacity+15)//16,16,c.num_key_value_heads,c.head_dim)
        self.cache = PagedKVStore(shape,device=draft.device,dtype=torch.bfloat16)
        self.slots = torch.arange(16,16+capacity,device=draft.device)
        self.prefix = ()

    def __call__(self,prefix,limit,sampler=None,proposals=None):
        import torch
        # Submitted draft tokens beyond the accepted prefix can be overwritten.
        start = min(len(self.prefix),len(prefix)-1)
        while self.prefix[:start] != prefix[:start]:
            start -= 1
        tokens = prefix
        with torch.inference_mode():
            for _ in range(limit):
                end = len(tokens)
                logits = self.draft.model.prefill_chunk(
                    torch.tensor(tokens[start:],device=self.draft.device),
                    self.slots[start:end],self.slots[:start],self.cache,sample=True)
                self.prefix = tokens
                if sampler is not None and sampler.temp:
                    from .rejection import distribution, draw
                    q = distribution(logits.float().cpu().numpy().reshape(-1), sampler)
                    proposals.append(q)
                    tokens += (draw(q, sampler.rng),)
                else:
                    tokens += (int(logits.argmax()),)
                start = end
        return tokens[len(prefix):]


class Speculation:
    def __init__(self, engine, request, width, draft):
        if not engine.config.prefill_chunk_size or engine.config.max_batch < 2:
            raise ValueError('speculative decoding requires chunked prefill and batch capacity >= 2')
        if type(width) is not int or width < 1:
            raise ValueError('speculative_tokens must be positive')
        self.width = min(width, engine.config.prefill_chunk_size-1,engine.config.max_batch-1)
        if self.width < 1:
            raise ValueError('prefill capacity must accommodate a draft and bonus token')
        if draft is not None and not isinstance(draft,DraftModel):
            raise ValueError('expected an Ember DraftModel')
        self.propose = draft.bind(engine,request.capacity_tokens) if draft else lookup
        self.stats = dict(source='model' if draft else 'lookup', proposed=0,accepted=0,verifications=0)


def proposal_widths(sched,requests,specs,room):
    """Share remaining verification rows without borrowing another page."""
    limits = [min(s.width,sched.block_size-r.processed%sched.block_size-1,
                  r.max_new_tokens-len(r.generated)-1) if s else 0
              for r,s in zip(requests,specs,strict=True)]
    if sum(limits)<=room:
        return limits
    widths = [0]*len(limits)
    active = [i for i,n in enumerate(limits) if n>0]
    while room>0 and active:
        if room<len(active):
            active.sort(key=lambda i:specs[i].stats['proposed'])
        share = max(1,room//len(active))
        for i in active:
            n = min(room,share,limits[i]-widths[i])
            widths[i] += n
            room -= n
        active = [i for i in active if widths[i]<limits[i]]
    return widths


def mixed_step(engine,plan,prefills,options):
    """Return rows still owed to the ordinary sampled/adapter paths."""
    sched = engine.scheduler
    selected,other,requests,specs = [],[],[],[]
    ordinary = []
    replay = engine.config.prefill_decode_overlap and engine.config.mode!='eager'
    for task in plan.tasks:
        r = sched.get(task.request_id)
        sampler = engine._sampling.get(task.request_id)
        spec = sampler.speculation if sampler else None
        if task.sample and r.generated and not r.adapter and spec:
            selected.append(task)
            requests.append(r)
            specs.append(spec)
        elif task.sample and not r.adapter and sampler is None and replay:
            ordinary.append(task)
        else:
            other.append(task)
    if not specs:
        return plan,prefills
    join,rest = [],[]
    for c in prefills:
        sampler = engine._sampling.get(c.request_id)
        if sched.get(c.request_id).adapter or (c.sample and sampler and
                (not sampler.speculation or sampler.temp)):
            rest.append(c)
        else:
            join.append(c)
    # Preserve the step's total token budget even when a separate sampler runs.
    limit = options.get('batch_token_budget') or options['token_budget']
    reserved = len(plan.tasks)+sum(len(c.token_ids) for c in prefills)
    room = min(limit-reserved,engine.config.prefill_capacity-len(selected)-sum(len(c.token_ids) for c in join))
    subplan = StepPlan(tuple(selected),plan.copies)
    if run_batch(engine,subplan,requests,specs,prefills=tuple(join),room=room,ordinary=tuple(ordinary)):
        return StepPlan(tuple(other)),tuple(rest)
    return plan,prefills


def greedy_rows(sched,ordinary,spare):
    """Borrow vacated batch lanes. Every row still gets a target prediction."""
    tasks,proposals = [],[]
    for t in ordinary:
        r = sched.get(t.request_id)
        limit = min(spare,sched.block_size-r.processed%sched.block_size-1,
                    r.max_new_tokens-len(r.generated)-1)
        draft = ()
        if limit>0 and r.generated:
            # Keep scheduler work bounded even for long prompts.
            suffix = tuple(r.generated[-128:])
            if len(suffix)<128:
                suffix = r.prompt_tokens[len(suffix)-128:]+suffix
            draft = lookup(suffix,limit)
        tasks.append(t)
        for i,token in enumerate(draft,1):
            tasks.append(TokenTask(t.request_id,token,t.position+i,t.write_slot+i,
                                   (),t.context_length+i,True,t.context_blocks))
        spare -= len(draft)
        proposals.append(draft)
    return StepPlan(tuple(tasks)),proposals


def greedy_choices(proposals,tokens):
    cursor = 0
    for draft in proposals:
        end = cursor+len(draft)+1
        yield accepted(draft,tokens[cursor:end])
        cursor = end


def commit_greedy(engine,tasks,proposals,tokens):
    """Only publish the accepted prefix and first correction, honoring EOS."""
    s = engine.scheduler
    batch = [(t,s.get(t.request_id),row)
             for t,row in zip(tasks,greedy_choices(proposals,tokens),strict=True)]
    for _,r,_ in batch:
        r.device_token = None
    bonus = 0
    for depth in range(max(len(row) for _,_,row in batch)):
        live,ids,sampled = [],{},{}
        for task,r,row in batch:
            if not r.finished and depth<len(row):
                live.append(task)
                ids[r.request_id] = row[depth]
                sampled[r.request_id] = r
        if not live:
            break
        completed = s.complete(StepPlan(tuple(live)),ids)
        engine._publish(sampled,completed)
        if depth:
            bonus += len(live)
    return bonus


def finish_mixed(engine,plan):
    """Fill only lanes already available in the original mixed decode bucket."""
    tasks = plan.tasks
    spare = min(engine._greedy_tail.get(t.request_id,0) for t in tasks)-len(tasks)
    if spare<=0 or not all(t.sample for t in tasks):
        return False
    s = engine.scheduler
    packed,drafts = greedy_rows(s,tasks,spare)
    result = engine._rpc('sample_batch',plan=StepPlan(packed.tasks,plan.copies),verify=True)
    tokens = result[0].get('verified',())
    vocab = engine.identity['model']['vocab_size']
    if len(tokens)!=len(packed.tasks) or any(type(t) is not int or not 0<=t<vocab for t in tokens):
        return False
    s.complete_copies(plan.copies)
    bonus = commit_greedy(engine,tasks,drafts,tokens)
    engine._tail_steps += 1
    engine._tail_bonus += bonus
    return True


def run_batch(engine,plan,requests,specs,*,prefills=(),room=None,ordinary=()):
    """One verification across private writable tails. Never allocate speculative pages."""
    sched = engine.scheduler
    count = len(requests)
    projection = min(engine.config.max_batch,engine.config.prefill_chunk_size)
    extra = projection-count-sum(c.sample for c in prefills)
    widths = proposal_widths(sched,requests,specs,extra if room is None else min(room,extra))
    drafts = [()] * count
    proposals = [[] for _ in requests]
    states = [(r.sampler.rng,r.sampler.rng.bit_generator.state) for r in requests if r.sampler.temp]
    stochastic = bool(states)

    def rollback():
        # The ordinary step still owns every copy and all uncommitted slots.
        for rng,state in states:
            rng.bit_generator.state = state
        for spec in specs:
            spec.stats['rollbacks'] = spec.stats.get('rollbacks',0)+1
        return False

    if any(widths):
        histories = [r.prompt_tokens+tuple(r.generated) for r in requests]
        # A small host history is already resident on the scheduler. Avoid
        # staging and synchronizing a separate all-rank command in that case.
        local_lookup = (ordinary or prefills) and sum(map(len,histories))<=512
        if not local_lookup and count>1 and all(s.propose is lookup for s in specs):
            drafts = engine._rpc('draft_lookup',histories=histories,widths=widths)[0]['drafts']
            if len(drafts)!=count:
                return rollback()
            for s in specs:
                s.stats['gpu_lookups'] = s.stats.get('gpu_lookups',0)+1
        else:
            for i,(r,s,h) in enumerate(zip(requests,specs,histories,strict=True)):
                if widths[i]:
                    try:
                        if isinstance(s.propose,DraftSession):
                            drafts[i] = s.propose(h,widths[i],r.sampler,proposals[i])
                        else:
                            drafts[i] = s.propose(h,widths[i])
                    except (ValueError, ArithmeticError):
                        return rollback()
    if not any(drafts):
        if prefills or stochastic or not engine.config.decode_fastpath:
            return False
        if ordinary:
            # A prior asynchronous decode may still name a relay slot.
            # Its standard path resolves the device token before replay.
            if any(sched.get(t.request_id).device_token is not None for t in ordinary):
                return False
            plan = StepPlan(plan.tasks+ordinary,plan.copies)
        ids = engine._rpc('execute',plan=plan)[0]['samples']
        for req in requests:
            if ids[req.request_id] in req.sampler.eos:
                req.sampler.reason = 'stop'
                req.eos_token_ids = (ids[req.request_id],)
        engine._complete_step(plan,ids)
        return True
    vocab = requests[0].sampler.vocab
    chunks = []
    for req,task,draft,width in zip(requests,plan.tasks,drafts,widths,strict=True):
        if len(draft)>width or any(type(t) is not int or not 0<=t<vocab for t in draft):
            return rollback()
        ids = (req.generated[-1],*draft)
        start = req.processed
        past = (() if engine.config.attention=='flashinfer' else
                tuple(sched._slot(req,i) for i in range(start)))
        chunks.append(ChunkPlan(req.request_id,start,ids,
                      tuple(range(task.write_slot,task.write_slot+len(ids))),past,True))
    n = sum(map(len,drafts))+count
    # Project every verification row but only the final token of a sampled prefill.
    rows = None
    if prefills:
        rows = list(range(n))
        end = n
        for c in prefills:
            end += len(c.token_ids)
            if c.sample:
                rows.append(end-1)
        n = len(rows)
    batch = tuple(chunks)+prefills
    plain = StepPlan(ordinary) if ordinary else None
    borrowed = None
    if (ordinary and engine.config.mixed_lookahead and not stochastic and not prefills
            and sched.paged_context and room>n-count):
        plain,borrowed = greedy_rows(sched,ordinary,min(count,room-(n-count)))
    replies = engine._rpc('sample_batch',chunks=batch,copies=plan.copies,
                           block_tables=tuple(sched.get(c.request_id).blocks for c in batch),
                           verify_rows=rows,verify=not stochastic,verify_logits=stochastic,
                           ordinary=plain)
    try:
        if ordinary:
            tokens = replies[0]['ordinary']
            if len(tokens)!=len(plain.tasks) or any(type(t) is not int or not 0<=t<vocab for t in tokens):
                return rollback()
        if stochastic:
            from .rejection import scores, correct
            verified = scores(replies,n,vocab)
        else:
            verified = replies[0]['verified']
            if len(verified)!=n or any(type(x) is not int or not 0<=x<vocab for x in verified):
                return rollback()
        cursor = 0
        choices = []
        for req,draft,q in zip(requests,drafts,proposals,strict=True):
            end = cursor+len(draft)+1
            packet = verified[cursor:end]
            if stochastic and req.sampler.temp:
                choices.append(correct(draft,packet,q,req.sampler))
            else:
                choices.append(accepted(draft,packet.argmax(1).tolist() if stochastic else packet))
            cursor = end
        tail = iter(verified[cursor:].argmax(1).tolist() if stochastic else verified[cursor:])
    except (ValueError,KeyError,ArithmeticError):
        return rollback()
    sched.complete_copies(plan.copies)
    for r in requests:
        r.device_token = None
    for i,spec in enumerate(specs):
        stat = spec.stats
        stat['proposed'] += len(drafts[i])
        stat['verifications'] += 1
        stat['max_verify_batch'] = max(count,stat.get('max_verify_batch',0))
        if ordinary or prefills:
            for k,v in (('mixed_steps',1),('ordinary_rows',len(ordinary)),
                        ('prefill_chunks',len(prefills))):
                stat[k] = stat.get(k,0)+v
    if borrowed is not None:
        if engine._greedy_tail is None:
            engine._greedy_tail = {}
        for t in ordinary:
            engine._greedy_tail[t.request_id] = count+len(ordinary)
        bonus = commit_greedy(engine,ordinary,borrowed,tokens)
        for spec in specs:
            stat = spec.stats
            stat['ordinary_bonus'] = stat.get('ordinary_bonus',0)+bonus
    elif ordinary:
        for t in ordinary:
            sched.get(t.request_id).device_token = None
        engine._complete_step(StepPlan(ordinary),dict(zip((t.request_id for t in ordinary),tokens,strict=True)))
    # Publish in generation order. A rejected suffix stays outside processed KV.
    for depth in range(max(map(len,choices))):
        live,values,sampled = [],{},{}
        for req,task,spec,draft,row in zip(requests,plan.tasks,specs,drafts,choices,strict=True):
            if req.finished or depth>=len(row):
                continue
            token = row[depth]
            if depth<len(draft) and draft[depth]==token:
                spec.stats['accepted'] += 1
            if token in req.sampler.eos:
                req.sampler.reason = 'stop'
                req.eos_token_ids = (token,)
            live.append(task)
            values[req.request_id] = token
            sampled[req.request_id] = req
        if not live:
            break
        completed = sched.complete(StepPlan(tuple(live)),values)
        engine._publish(sampled,completed)
    for c in prefills:
        req = sched.get(c.request_id)
        token = next(tail) if c.sample else None
        if c.sample and getattr(req,'sampler',None):
            req.sampler.accept(token,req)
        done = sched.complete_chunk(c,token)
        engine._chunk_steps += 1
        engine._publish({c.request_id:req} if c.sample else {},done)
    return True
