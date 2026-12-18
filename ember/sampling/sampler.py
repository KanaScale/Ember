"""Opt-in per-request decoding. All mutable selection state stays on the coordinator."""
from collections import Counter
import math
import time

import numpy as np

from ember.scheduling.scheduler import Request


class Sampler:
    def __init__(self, tokenizer, vocab, prompt, eos, *, temperature=0., top_k=0, top_p=1.,
                 seed=None, logprobs=None, stop=(), stop_token_ids=(), min_tokens=0, sampling_backend='auto',
                 frequency_penalty=0., presence_penalty=0., repetition_penalty=1., logit_bias=None):
        if any(type(x) not in (float,int) or not math.isfinite(x) for x in
               (temperature, top_p, frequency_penalty, presence_penalty, repetition_penalty)):
            raise ValueError('sampling parameters must be finite')
        if (temperature < 0 or not 0 < top_p <= 1 or repetition_penalty <= 0 or
                type(top_k) is not int or not 0 <= top_k <= vocab or
                type(min_tokens) is not int or min_tokens < 0 or
                (seed is not None and (type(seed) is not int or seed < 0)) or
                (logprobs is not None and (type(logprobs) is not int or not 0 <= logprobs <= 20))):
            raise ValueError('invalid sampling parameters')
        if isinstance(stop,str):
            stop = (stop,)
        if not isinstance(stop,(list,tuple)) or any(not isinstance(x,str) or not x for x in stop):
            raise ValueError('expected nonempty stop strings')
        if not isinstance(stop_token_ids,(list,tuple)) or any(
                type(x) is not int or not 0 <= x < vocab for x in stop_token_ids):
            raise ValueError('invalid stop token ids')
        self.bias = {int(k):float(v) for k,v in (logit_bias or {}).items()}
        if any(not 0 <= k < vocab or not math.isfinite(v) or abs(v)>100 for k,v in self.bias.items()):
            raise ValueError('invalid logit bias')
        self.tokenizer, self.vocab = tokenizer, vocab
        self.eos = {t for t in eos if 0 <= t < vocab}.union(stop_token_ids)
        self.stop, self.minimum = tuple(stop), min_tokens
        if sampling_backend not in ('auto','cpu','gpu'):
            raise ValueError('invalid sampling_backend')
        self.backend = sampling_backend
        self.temp, self.k, self.p = temperature, top_k, top_p
        self.rng = np.random.default_rng(seed)
        self.logprobs, self.records = logprobs, []
        self.freq, self.presence, self.repeat = frequency_penalty, presence_penalty, repetition_penalty
        self.seen = set(prompt) if repetition_penalty != 1 else set()
        self.counts = Counter()
        self.speculation = None
        self.constraint = None
        self.reason, self.text, self.error = 'length', None, None

    def can_sample_on_device(self, *, scores=False):
        details = scores and self.logprobs is not None
        constrained = scores and self.constraint is not None
        return (self.backend!='cpu' and (details or constrained or self.temp>0)
                and (constrained or self.constraint is None)
                and (details or self.logprobs is None) and not self.freq and not self.presence
                and self.repeat==1 and self.speculation is None and self.vocab<=1<<24)

    def device_draw(self, request):
        mask = tuple(self.eos) if len(request.generated) < self.minimum else ()
        allowed = self.constraint.packed() if self.constraint is not None else None
        return (self.temp,self.k,self.p,self.rng.random() if self.temp else 0.,
                self.bias,mask,self.logprobs,allowed)

    def choose(self, row, request):
        scores = np.array(row,dtype=np.float64)
        for token, bias in self.bias.items():
            scores[token] += bias
        if self.repeat != 1:
            for i in self.seen:
                scores[i] *= self.repeat if scores[i] < 0 else 1/self.repeat
        for i,n in self.counts.items():
            scores[i] -= self.freq*n + self.presence
        pos = len(request.generated)
        if pos < self.minimum:
            scores[list(self.eos)] = -np.inf
        if self.constraint:
            self.constraint.apply(scores)
        if not np.isfinite(scores).any():
            raise ValueError('no token satisfies the requested constraints')
        if self.temp:
            scores -= scores.max()
            with np.errstate(over='ignore'):
                scores /= self.temp
        if self.temp or self.logprobs is not None:
            scores -= scores.max()
            probs = np.exp(scores)
            z = probs.sum()
            probs /= z
        if self.temp:
            if self.k or self.p < 1:
                order = np.argsort(-scores,kind='stable')[:self.k or None]
                if self.p < 1:
                    cumulative = probs[order].cumsum()
                    order = order[:np.searchsorted(cumulative,self.p*cumulative[-1])+1]
                token = int(self.rng.choice(order,p=probs[order]/probs[order].sum()))
            else:
                token = int(self.rng.choice(self.vocab,p=probs))
        else:
            token = int(scores.argmax())
        if self.logprobs is not None:
            norm = math.log(z)
            top = np.argsort(-scores,kind='stable')[:self.logprobs] if self.logprobs else ()
            self.records.append(dict(token_id=token, logprob=float(scores[token]-norm),
                top_logprobs=[dict(token_id=int(i),logprob=float(scores[i]-norm))
                              for i in top if np.isfinite(scores[i])]))
        return self.accept(token, request)

    def accept(self, token, request):
        pos = len(request.generated)
        if self.repeat != 1:
            self.seen.add(token)
        if self.freq or self.presence:
            self.counts[token] += 1
        if self.constraint and self.constraint.advance(token):
            self.reason = 'stop'
            self.text = self.tokenizer.decode(request.generated,skip_special_tokens=True)
        elif token in self.eos:
            self.reason = 'stop'
            self.text = self.tokenizer.decode(request.generated,skip_special_tokens=True)
        elif self.stop and pos+1 >= self.minimum:
            text = self.tokenizer.decode([*request.generated,token],skip_special_tokens=True)
            cutoff = min((text.index(t) for t in self.stop if t in text),default=None)
            if cutoff is not None:
                self.reason, self.text = 'stop', text[:cutoff]
        if self.reason == 'stop':
            request.eos_token_ids = (token,)
        return token

    def result(self, result):
        result['finish_reason'] = self.reason
        if self.text is not None:
            result['text'] = self.text
        if self.speculation:
            result['speculation'] = self.speculation.stats
        if self.logprobs is not None:
            result['logprobs'] = self.records
        return self.constraint.finish(result) if self.constraint else result


def submit(engine, prompt, count, options, future, sink=None, priority=0, adapter=None,cache_salt=None):
    if engine.config.ep_attention_dp:
        raise ValueError('sampling needs shared attention across a replica')
    if type(count) is not int or count < 1:
        raise ValueError('max_new_tokens must be positive')
    ids = engine.tokenizer.encode(prompt, add_special_tokens=True) if isinstance(prompt,str) else list(prompt)
    vocab = engine.identity['model']['vocab_size']
    if not ids or any(type(i) is not int or not 0 <= i < vocab for i in ids):
        raise ValueError('expected nonempty text or vocabulary token IDs')
    eos = engine.stop_tokens.resolve(engine.tokenizer.eos_token_id)
    request = Request(future.request_id,tuple(ids),count,priority=priority,adapter=adapter,cache_salt=cache_salt)
    constraint = {k:options.pop(k) for k in ('grammar','regex','json_schema','tools','tool_choice') if k in options}
    width = options.pop('speculative_tokens',None)
    draft = options.pop('draft_model',None)
    request.sampler = Sampler(engine.tokenizer,vocab,ids,eos,**options)
    if width is not None or draft is not None:
        from .speculation import Speculation
        if constraint or options.keys()-{'temperature','top_k','top_p','seed','sampling_backend'}:
            raise ValueError('speculation supports temperature, top_k, top_p and seed only')
        request.sampler.speculation = Speculation(engine,request,4 if width is None else width,draft)
    if constraint:
        if request.sampler.stop or options.get('stop_token_ids'):
            raise ValueError('constraints define their own stopping condition')
        from .constraints import Constraint
        try:
            request.sampler.constraint = Constraint(engine,vocab,**constraint)
        except (RuntimeError, TypeError, KeyError) as exc:
            raise ValueError(str(exc)) from exc
    if request.sampler.backend == 'gpu' and not request.sampler.can_sample_on_device(scores=getattr(engine,'_score_graph',False)):
        raise ValueError('requested sampling options are unavailable on the GPU backend')
    if request.sampler.minimum > count:
        raise ValueError('min_tokens exceeds max_new_tokens')
    engine._enqueue_requests([(request,future,sink,time.perf_counter() if engine.profile else 0.)])
    return future


def select(engine, replies, requests, greedy=()):
    vocab = engine.identity['model']['vocab_size']
    parts = [np.frombuffer(r['scores'], dtype=np.float32) for r in replies if r['scores']]
    result = {}
    if greedy:
        tail = 2 * len(greedy)
        candidates = np.stack([p[-tail:].reshape(-1, 2) for p in parts])
        # Replies are rank ordered. First maximum wins across vocabulary shards.
        winners = candidates[:, :, 0].argmax(axis=0)
        for row, (i, rank) in enumerate(zip(greedy, winners, strict=True)):
            request = requests[i]
            result[request.request_id] = int(candidates[rank, row, 1])
            request.device_token = None
        parts = [p[:-tail] for p in parts]
        requests = [r for r in requests if r.request_id not in result]
    if not requests:
        return result
    parts = [p.reshape(len(requests), -1) for p in parts]
    values = np.concatenate(parts,axis=1)[:, :vocab] if len(parts)>1 else parts[0][:,:vocab]
    for request,row in zip(requests,values,strict=True):
        sampler = engine._sampling.get(request.request_id)
        if sampler is None:
            token = int(row.argmax())
        else:
            try:
                if sampler.error is not None:
                    raise sampler.error
                token = sampler.choose(row,request)
            except Exception as exc:
                # Retire only this request using the scheduler's ordinary stop path.
                sampler.error = exc
                token = 0
                request.eos_token_ids = (token,)
        result[request.request_id] = token
        request.device_token = None
    return result


def score_batch(engine, tasks, **kwargs):
    # Index only rows that actually project a token, not intermediate prefill chunks.
    requests = [engine.scheduler.get(t.request_id) for t in tasks if t.sample]
    if getattr(engine,'_adapters',None):
        aliases = tuple(engine.scheduler.get(t.request_id).adapter for t in tasks)
        if any(aliases):
            kwargs['adapters'] = aliases
    greedy = tuple(i for i,r in enumerate(requests) if engine._sampling.get(r.request_id) is None)
    if len(greedy)==len(requests):
        if 'adapters' not in kwargs:
            if 'plan' in kwargs:
                engine._execute_step(kwargs['plan'])
                return None
            return engine._rpc('prefill_batch', **kwargs)[0]['samples']
        if 'plan' in kwargs and engine._adapter_slots:
            from ember.weights.graph_lora import AdapterStep, graph_batch
            plan = kwargs['plan']
            ids = tuple(engine._adapter_slots.get(k,0) for k in aliases)
            if graph_batch(engine.config.lora_graph,ids,engine.config.decode_plan.lookup[len(ids)]):
                engine._execute_step(AdapterStep(plan.tasks,plan.copies,ids))
                return None
    scores = getattr(engine,'_score_graph',False)
    if scores and 'plan' in kwargs and len(requests)==len(tasks):
        if 'adapters' in kwargs and engine._adapter_slots:
            from ember.weights.graph_lora import AdapterStep, graph_batch
            ids = tuple(engine._adapter_slots.get(k,0) for k in aliases)
            if graph_batch(engine.config.lora_graph,ids,engine.config.decode_plan.lookup[len(ids)]):
                plan = kwargs['plan']
                kwargs['plan'] = AdapterStep(plan.tasks,plan.copies,ids)
                del kwargs['adapters']
        if 'adapters' not in kwargs:
            kwargs['replay_scores'] = True
    # The existing greedy candidate contract carries global IDs as exact FP32 integers.
    if engine.identity['model']['vocab_size'] > 1 << 24:
        greedy = ()
    draws = []
    for i, req in enumerate(requests):
        sampler = engine._sampling.get(req.request_id)
        if sampler and sampler.can_sample_on_device(scores=scores):
            try:
                draws.append((i, sampler.device_draw(req)))
            except Exception as exc:
                # Match host selection: retire only the failing grammar request.
                sampler.error = exc
    replies = engine._rpc('sample_batch', greedy_rows=greedy, draws=draws, **kwargs)
    if not requests:
        return {}
    if not draws:
        return select(engine, replies, requests, greedy)
    # Rank zero prefixes each draw with a token and optional compact top-logprobs.
    values = replies[0]['scores']
    payload = np.frombuffer(values,dtype=np.float32)
    offset = 0
    result = {}
    for i,_ in draws:
        req = requests[i]
        sampler = engine._sampling[req.request_id]
        value = payload[offset]
        offset += 1
        if sampler.logprobs is not None:
            end = offset+1+2*sampler.logprobs
            top = [dict(token_id=int(t),logprob=float(p)) for t,p in
                   payload[offset+1:end].reshape(-1,2) if np.isfinite(p)]
            sampler.records.append(dict(token_id=int(value),logprob=float(payload[offset]),top_logprobs=top))
            offset = end
        try:
            if value < 0:
                raise ValueError('no finite sampling distribution')
            result[req.request_id] = sampler.accept(int(value),req)
        except Exception as exc:
            sampler.error = exc
            req.eos_token_ids = (0,)
            result[req.request_id] = 0
        req.device_token = None
    replies[0]['scores'] = memoryview(values)[4*offset:]
    rest = [r for r in requests if r.request_id not in result]
    if rest:
        positions = tuple(i for i,r in enumerate(rest) if engine._sampling.get(r.request_id) is None)
        result.update(select(engine,replies,rest,positions))
    return result


def step(engine, options):
    """A pure adapter decode can consume the previous relay slot on device."""
    relay = engine._adapter_slots and not any(engine._sampling.values())
    if engine._pending_decode is not None and not relay:
        engine._rpc('flush')
    sched = engine.scheduler
    if engine.config.schedule.chunk_size:
        iteration = sched.plan_iteration(**options)
        plan, chunks, copies = iteration.decode, iteration.prefills, iteration.copies
    else:
        plan = sched.plan()
        chunks, copies = (), plan.copies
    if not plan.tasks and not chunks and engine._pending_decode is not None:
        engine._rpc('flush')
    if plan.tasks:
        from ember.scheduling.scheduler import StepPlan
        plan = StepPlan(plan.tasks,copies)
        if engine._speculating and engine.config.mixed_speculation:
            from .speculation import mixed_step
            plan,chunks = mixed_step(engine,plan,chunks,options)
            copies = plan.copies
        elif not chunks and getattr(engine._sampling.get(plan.tasks[0].request_id),'speculation',None):
            specs = [getattr(engine._sampling.get(t.request_id),'speculation',None) for t in plan.tasks]
            if all(specs) and all(t.sample for t in plan.tasks):
                from .speculation import run_batch
                batch = [sched.get(t.request_id) for t in plan.tasks]
                if all(r.generated for r in batch) and run_batch(engine,plan,batch,specs):
                    return
    if plan.tasks:
        tokens = score_batch(engine, plan.tasks, plan=plan)
        if tokens is not None:
            engine._complete_step(plan, tokens)
        copies = ()
    if chunks:
        tokens = score_batch(engine, chunks, chunks=chunks, copies=copies,
                             block_tables=tuple(sched.get(c.request_id).blocks for c in chunks))
        sched.complete_copies(copies)
        for c in chunks:
            req = sched.get(c.request_id)
            done = sched.complete_chunk(c,tokens.get(c.request_id))
            engine._chunk_steps += 1
            engine._publish({c.request_id:req} if c.sample else {},done)
