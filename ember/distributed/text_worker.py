"""A single scheduling owner for text tasks and hybrid TP groups. HTTP threads only enqueue requests."""
from collections import deque
from concurrent.futures import Future, InvalidStateError
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from time import perf_counter
import hashlib

from ember.execution.text_protocol import TextCodec


class _Result(Future):
    def abort(self):
        self.cancel()


@dataclass
class _Job:
    future: _Result
    rows: list
    body: dict
    results: list = field(default_factory=list)

    priority: int = 0
    deadline: float = 0.

    @property
    def generated(self):
        return self.results

    def publish(self,token):
        self.results.append(token)
        if self.body['sink'] is not None:
            self.body['sink'].put(self.results.copy())

    def unpack(self, value):
        if isinstance(value,tuple):
            value,record = value
            self.body['sampler'].records.append(record)
        return value

    @property
    def capacity_tokens(self):
        return sum(map(len,self.rows))+self.body.get('limit',1)-1

    def expired(self):
        if not self.deadline or perf_counter()<self.deadline:
            return False
        try:
            self.future.set_exception(TimeoutError('task deadline exceeded'))
        except InvalidStateError:
            pass
        return True

    def finish(self, value):
        if self.expired():
            return
        try:
            self.future.set_result(value)
        except InvalidStateError:
            if not self.future.cancelled():
                raise


def _start(c, codec, rank=0, marks=None):
    from ember.graphs.persistence import prepare_foundry, RankArchive
    hybrid = c.task == 'hybrid'
    snapshot = RankArchive(c.archive) if c.mode == 'load' else None
    if snapshot:
        snapshot.verify()
        c.check_archive(snapshot.record['compatibility'])
        if snapshot.record['compatibility'].get('hybrid_tp',{}).get('rank',0)!=rank:
            raise ValueError('hybrid archive rank mismatch')
    if c.mode in ('save', 'load'):
        from ember.graphs.restore_init import configure_runtime
        configure_runtime()
        prepare_foundry(c.mode, c.archive, c.base_addr, c.region_size, snapshot=snapshot,
                        graph_kind='decode' if hybrid else 'prefill')
    import torch
    from ember.execution.text_execution import TaskExecution
    cfg = codec.cfg
    dtype = getattr(torch, c.dtype)
    source = Path(c.model)
    description = dict(version=1, task=c.task, batch=c.max_batch, context=c.max_context, dtype=c.dtype,
        torch=str(torch.__version__), device=list(torch.cuda.get_device_capability()) if c.device=='cuda' else 'cpu',
        config=hashlib.sha256((source/'config.json').read_bytes()).hexdigest(),
        tokenizer=hashlib.sha256((source/'tokenizer.json').read_bytes()).hexdigest(),
        weights=[[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(source.glob('*.safetensors'))])
    from ember.models.adapter import text_task_adapter
    adapter = text_task_adapter(cfg['model_type'], c.task)
    if hybrid:
        from ember.cache.kv_cache import CacheGeometry, PagedKVStore
        from ember.cache.recurrent import RecurrentState
        from ember.scheduling.recurrent import RecurrentScheduler
        saved = snapshot.record['execution_resources']['contracts']['recurrent'] if snapshot else None
        from ember.weights.projection import head_partition
        first, kv = head_partition(cfg['num_attention_heads'],cfg['num_key_value_heads'],c.tp_size,rank)
        options = {}
        if c.tp_size>1:
            from ember.distributed.collective import Collective
            import torch.distributed as dist
            visual_rows = c.chunk_size if c.vision_cache_mib is not None else 0
            rows = max(8,visual_rows,c.max_batch*(2 if c.mtp else 1))
            collect = Collective(dist.group.WORLD,rows*cfg['hidden_size'],dtype,fastpath=True)
            collect.prepare()
            slices = snapshot.record['compatibility']['hybrid_tp']['slices'] if snapshot else {}
            options.update(collective=collect,slices=slices,restore=bool(snapshot))
            description['hybrid_tp'] = dict(version=1,width=c.tp_size,rank=rank,
                                            slices=slices,reduction=collect.routes())
            if cfg['num_key_value_heads'] < c.tp_size:
                description['hybrid_tp']['kv_heads'] = [first, kv]
            if visual_rows:
                description['hybrid_tp']['visual_rows']=visual_rows
        if marks is not None:
            marks['binding'] = perf_counter()
        model = adapter.from_directory(source,c.max_batch,c.checkpoints,device=c.device,
                                       dtype=dtype,saved=saved,**options)
        state = RecurrentState(model.plan, c.device)
        geometry = CacheGeometry(model.full_layers, c.num_blocks, c.block_size, kv, cfg['head_dim'])
        cache = PagedKVStore(geometry, device=c.device, dtype=dtype)
        scheduler = RecurrentScheduler(state, max_batch=c.max_batch, max_context=c.max_context,
                                        block_size=c.block_size, num_blocks=c.num_blocks)
        description.update(result='scores-v1' if c.task_sampling else 'greedy-token', geometry=vars(geometry), recurrent=model.plan.description())
        if snapshot:
            layout = snapshot.record['compatibility'].get('hybrid_shapes')
        else:
            decode = [1 << i for i in range(c.max_batch.bit_length())]
            limit = min(c.chunk_size, c.max_context, 8)
            chunks = [1 << i for i in range(1, limit.bit_length())]
            layout = dict(decode=decode, prefill=chunks, max_chunk=chunks[-1] if chunks else 1)
            if c.context_bucket:
                layout.update(short=c.context_bucket, page=c.block_size)
        if layout:
            if layout.get('page',c.block_size)!=c.block_size:
                raise ValueError('hybrid page size differs from SAVE')
            description['hybrid_shapes'] = layout
        execution = TaskExecution(c, model, description, cache, state)
        if c.tp_size>1:
            execution.resource_providers = (collect,)
    else:
        model = adapter(source, c.device, dtype, codec.labels)
        description.update(result='last-l2' if c.task=='embed' else 'last-yes-probability',
                           labels=codec.labels, pool='last-valid', padding='right')
        scheduler = None
        execution = TaskExecution(c, model, description)
    if c.mtp:
        from ember.models.mtp import MTP
        base = dict(depth=1,slots=c.max_batch,widths=layout['decode'])
        prepared = dict(version=3,**base,prefill=[1,*layout['prefill']])
        spec = snapshot.record['compatibility']['mtp'] if snapshot else prepared
        if spec.get('version')==1:
            slots = 1
        elif spec in (dict(version=2,**base),prepared):
            slots = c.max_batch
        else:
            raise ValueError('unsupported MTP graph layout')
        description['mtp'] = spec
        execution.mtp = MTP.load(c,cfg,model,slots,slices=slices if c.tp_size>1 else None)
    if marks is not None:
        marks['graphs'] = perf_counter()
    execution.start(snapshot)
    return execution, scheduler


class TextWorker:
    state = 'starting'
    _failure = None
    _vision = None
    _mtp = None
    _group = _admission = None

    def __init__(self, config, *, devices=None):
        self.devices = devices
        started = perf_counter()
        self.config = config
        self.queue, self.lock = Queue(), Lock()
        if config.max_inflight_requests or config.max_inflight_tokens:
            from ember.scheduling.admission import Admission
            self._admission = Admission(config.max_inflight_requests,config.max_inflight_tokens)
        self.ready = Future()
        self.tokenizer = TextCodec(config)
        self.launch = dict(begin=started,metadata=perf_counter(),overlap=self.tokenizer.deferred)
        self.counters = dict(batches=0, rows=0, combined_batches=0, dropped=0)
        if config.task == 'hybrid':
            from ember.scheduling.generation import StopTokens
            self.identity = dict(model=self.tokenizer.cfg)
            self.stop_tokens = StopTokens(config.model, self.tokenizer.eos_token_id)
            self.submit_generation = self._generate
        else:
            self.endpoint = '/v1/embeddings' if config.task=='embed' else '/v1/rerank'
        self.thread = Thread(target=self._run, name='ember-text-worker', daemon=True)
        self.thread.start()
        self.ready.result()
        self.startup = perf_counter()-started

    def _put(self, rows, body, priority=0, timeout_ms=None):
        if type(priority) is not int or not 0<=priority<=255:
            raise ValueError('invalid priority')
        if timeout_ms is not None and (type(timeout_ms) is not int or timeout_ms<=0):
            raise ValueError('invalid timeout_ms')
        job = _Job(_Result(),rows,body,priority=priority,
                   deadline=perf_counter()+timeout_ms/1000 if timeout_ms else 0.)
        with self.lock:
            if self.state != 'ready':
                raise RuntimeError('text worker unavailable')
            if self._admission:
                self._admission.reserve([(job,job.future)])
            if self.config.task!='hybrid':
                job.future.enqueued = perf_counter()
                job.future.batch_at_submit = self.counters['batches']
            self.queue.put(job)
        return job.future

    def submit_task(self, body):
        if not isinstance(body,dict):
            raise ValueError('expected a JSON object')
        body = body.copy()
        priority,timeout = body.pop('priority',0),body.pop('timeout_ms',None)
        return self._put(self.tokenizer.prepare(body),body,priority,timeout)

    def _generate(self, prompt, limit, *, sink=None, priority=0, timeout_ms=None, cache_salt=None, **opts):
        if type(limit) is not int or limit <= 0:
            raise ValueError('hybrid generation requires a positive limit')
        ids = self.tokenizer.ids(prompt)
        if len(ids)+limit-1 > self.config.max_context:
            raise ValueError('context exceeded')
        if cache_salt is not None:
            from ember.scheduling.scheduler import validate_salt
            validate_salt(cache_salt)
        body = dict(limit=limit, sink=sink,cache_salt=cache_salt)
        if opts.get('temperature')==0:
            opts.pop('temperature')
        if opts:
            width = opts.pop('speculative_tokens',None)
            kind='sampler' if width is None else 'mtp'
            allowed={'temperature','seed','top_k','top_p'}
            if kind=='sampler':
                if not self.config.task_sampling:
                    raise ValueError('ordinary sampling requires --task-sampling')
                allowed.add('logprobs')
            elif self._mtp is None or type(width) is not int or width!=1:
                raise ValueError('hybrid speculation requires --mtp and speculative_tokens=1')
            if kind=='mtp' and self._group and opts.get('temperature',0):
                raise ValueError('distributed MTP requires greedy sampling')
            if opts.keys()-allowed:
                raise ValueError('unsupported hybrid sampling options')
            from ember.scheduling.sampling import Sampler
            body[kind] = Sampler(self.tokenizer,self.tokenizer.cfg['vocab_size'],ids,
                                  self.stop_tokens.ids,**opts)
        return self._put([ids],body,priority,timeout_ms)

    def submit_images(self, prompt, images, max_new_tokens=32, *, sink=None, priority=0, timeout_ms=None,cache_salt=None):
        if self._vision is None:
            raise ValueError('image input requires --vision-cache-mib')
        visual = self._vision.plan(prompt, images, max_new_tokens)
        return self.submit_visual(visual,max_new_tokens,sink,priority,timeout_ms,cache_salt)

    def submit_visual(self,visual,limit,sink,priority=0,timeout_ms=None,cache_salt=None):
        if cache_salt is not None:
            from ember.scheduling.scheduler import validate_salt
            validate_salt(cache_salt)
            visual=visual.scoped(cache_salt)
        return self._put([visual.ids],dict(limit=limit,sink=sink,visual=visual,cache_salt=cache_salt),priority,timeout_ms)

    def generate(self, prompt, limit):
        return self.submit_generation(prompt, limit).result()

    def execution_stats(self):
        if self._admission:
            self.counters['admission'] = self._admission.stats()
        if self._group:
            g = self._group
            return dict(**self.counters,task=self.config.task,startup_seconds=self.startup,
                        capabilities=self.config.capabilities(),ranks=g.ranks,launch=self.launch,
                        vision=self._vision.report() if self._vision else None,
                        mtp=dict(active=len(g.mtp.live),slots=g.mtp.capacity) if g.mtp else None,
                        captures=sum(r['captures'] for r in g.ranks),buckets=g.counters,
                        replays=sum(g.counters.values()),hits=self.scheduler.prefix.hit_tokens,
                        preemptions=self.scheduler.preemptions)
        g = self.execution.graphs
        return dict(**self.counters, task=self.config.task, startup_seconds=self.startup,
                    capabilities=self.config.capabilities(),graph_keys=sorted(g.entries),
                    captures=g.capture_calls, replays=sum(g.graph_replay_buckets.values()),
                    graph_kind=self.execution.graph_kind, graphs=len(g.entries),
                    vision=self._vision.report() if self._vision else None,
                    mtp=(dict(active=len(self._mtp.live),slots=self._mtp.state.plan.slots,
                              host_score_bytes=self._mtp.transferred,
                              correction_seconds=self._mtp.correction_seconds) if self._mtp else None),
                    calls=self.execution.calls.copy(), buckets=g.graph_replay_buckets.copy(),
                    init=g.materialize_seconds, resources=self.memory,
                    preemptions=self.scheduler.preemptions if self.scheduler else 0,
                    hits=self.scheduler.prefix.hit_tokens if self.scheduler else 0)

    def profile_report(self):
        raise RuntimeError('use /stats for text tasks')

    def close(self):
        with self.lock:
            if self.state == 'ready':
                self.state = 'closing'
                self.queue.put(None)
        self.thread.join()

    def _run(self):
        pending, active = deque(), {}
        try:
            if self.config.tp_size>1:
                from .hybrid_group import HybridGroup
                self.execution = self._group = HybridGroup(self.config,self.tokenizer,self.launch,devices=self.devices)
                self.scheduler = self._group.scheduler
            else:
                self.execution, self.scheduler = _start(self.config, self.tokenizer)
                self.memory = self.execution.resources.memory_report()
            self._mtp = self.execution.mtp
            if self._group and self.config.vision_cache_mib is not None:
                from .visual_group import GroupVision
                self._vision=GroupVision(self.config,self.tokenizer,self._group)
            elif self.config.vision_cache_mib is not None:
                if not self.execution.layout:
                    raise ValueError('vision needs a hybrid archive with independent rotary positions')
                from ember.models.dynamic_vision import DynamicVision
                self._vision = DynamicVision(self.config, self.tokenizer, self.execution.model)
            self.state = 'ready'
            self.ready.set_result(None)
            if self._group:
                from contextlib import nullcontext
                scope = nullcontext()
            else:
                import torch
                scope = torch.inference_mode()
            with scope:
                serial = count()
                closing = False
                while pending or active or not closing:
                    # Drain a snapshot so a stream of arrivals cannot delay a decode step.
                    sort = False
                    for _ in range(max(1,self.queue.qsize()) if not closing else 0):
                        try:
                            job = self.queue.get(block=not (pending or active))
                        except Empty:
                            break
                        if job is None:
                            closing = True
                        elif job.future.cancelled():
                            self.counters['dropped'] += 1
                        else:
                            sort |= bool(job.priority or (pending and pending[0].priority))
                            pending.append(job)
                    if pending:
                        if any(j.deadline or j.future.cancelled() for j in pending):
                            pending = deque(j for j in pending if not (j.future.cancelled() or j.expired()))
                        if sort:
                            pending = deque(sorted(pending,key=lambda j:-j.priority))
                    if not (pending or active):
                        continue
                    if self.scheduler:
                        self._iteration(pending, active, serial)
                    else:
                        self._pool(pending)
            if self._group:
                self._group.shutdown(True)
            else:
                if self.config.device == 'cuda':
                    torch.cuda.synchronize()
                self.execution.graphs.close()
            self.state = 'closed'
        except BaseException as exc:
            if self._group:
                self._group.shutdown(False)
            with self.lock:
                self.state, self._failure = 'failed', exc
                if not self.ready.done():
                    self.ready.set_exception(exc)
                while not self.queue.empty():
                    pending.append(self.queue.get_nowait())
                jobs = list(pending)+list(active.values())
            for job in jobs:
                if job is not None and not job.future.done():
                    try:
                        job.future.set_exception(exc)
                    except InvalidStateError:
                        pass

    def _pool(self, pending):
        # Round robin across requests. A single large rerank cannot monopolize a batch.
        owners, rows = [], []
        for job in tuple(pending):
            if job.future.cancelled():
                pending.remove(job)
                self.counters['dropped'] += 1
        offsets = [len(j.results) for j in pending]
        while len(rows) < self.config.max_batch:
            before = len(rows)
            for i, job in enumerate(pending):
                if offsets[i] < len(job.rows):
                    owners.append(job)
                    rows.append(job.rows[offsets[i]])
                    offsets[i] += 1
                    if len(rows) == self.config.max_batch:
                        break
            if len(rows) == before:
                break
        if not rows:
            return
        now = perf_counter()
        for job in owners:
            f=job.future
            if hasattr(f,'enqueued'):
                f.queue_seconds = now-f.enqueued
                f.waited = self.counters['batches']>f.batch_at_submit
                del f.enqueued
        scores = self.execution.pool(rows)
        self.counters['batches'] += 1
        self.counters['rows'] += len(rows)
        self.counters['combined_batches'] += len({id(j) for j in owners}) > 1
        for job, result in zip(owners, scores, strict=True):
            job.results.append(result)
            if len(job.results) == len(job.rows):
                job.finish(self.tokenizer.finish(job.body, job.rows, job.results))
                pending.remove(job)

    def _iteration(self, pending, active, serial):
        s,c=self.scheduler,self.config
        for key, job in list(active.items()):
            if job.future.cancelled() or job.expired():
                if 'mtp' in job.body:
                    self._mtp.release(key)
                else:
                    s.abort(key)
                    if 'visual' in job.body:
                        self._vision.release(job.body['visual'])
                del active[key]
                self.counters['dropped'] += 1
        encoding=[] if self._vision else None
        # Older MTP archives have just one private verification slot. Scan
        # pending once so an occupied slot cannot stall ordinary decodes.
        for _ in range(len(pending)):
            if len(active) >= c.max_batch:
                if record:=getattr(pending[0].body.get('sink'),'http_record',None):
                    record.blocked('batch_capacity')
                break
            job = pending.popleft()
            if 'mtp' in job.body and not self._mtp.state.free:
                if record:=getattr(job.body.get('sink'),'http_record',None):
                    record.blocked('mtp_slots')
                pending.append(job)
                continue
            if job.future.cancelled():
                continue
            key = str(next(serial))
            active[key] = job
            if 'mtp' in job.body:
                sink = job.body['sink']
                if hasattr(sink,'admitted'):
                    sink.admitted()
                if record:=getattr(sink,'http_record',None):
                    record.prompt = len(job.rows[0])
                self._mtp.start(key,job)
                self.counters['mtp_requests'] = self.counters.get('mtp_requests',0)+1
                continue
            visual = job.body.get('visual')
            if visual:
                if not self._vision.admit(visual):
                    if record:=getattr(job.body.get('sink'),'http_record',None):
                        record.blocked('vision_budget')
                    del active[key]
                    pending.append(job)
                    continue
                encoding.append((key,job))
                continue
            self._submit(key,job)
        # A text decode (including a newly admitted short prompt) gets a turn
        # before a cold vision batch. Encoded requests join the next step.
        if encoding and self._vision.text_first:
            self._step(active)
        if encoding:
            if self._vision.batching:
                self._encode(encoding,active)
            else:
                for item in encoding:
                    self._encode([item],active)
        if not encoding or not self._vision.text_first:
            self._step(active)

    def _submit(self,key,job):
        from ember.scheduling.scheduler import Request
        visual=job.body.get('visual')
        request=Request(key,job.rows[0],job.body['limit'],self.stop_tokens.ids,
                        adapter=visual.namespace if visual else None,cache_salt=job.body.get('cache_salt'))
        if job.body['sink'] is not None:
            request.watch(job.body['sink'])
        self.scheduler.submit(request)

    def _encode(self,encoding,active):
        items=[(j.body['visual'],j.future.cancelled) for _,j in encoding]
        failed=self._vision.bind_many(items)
        for i,(key,job) in enumerate(encoding):
            if i in failed:
                try:
                    job.future.set_exception(failed[i])
                except InvalidStateError:
                    pass
            if job.future.done() or job.expired():
                self._vision.release(job.body['visual'])
                del active[key]
                self.counters['dropped']+=1
            else:
                self._submit(key,job)

    def _step(self,active):
        s,e,c=self.scheduler,self.execution,self.config
        if self._mtp and self._mtp.live:
            for key, result in self._mtp.advance().items():
                job = active[key]
                job.finish(dict(**result,text=self.tokenizer.decode(result['token_ids'])))
                del active[key]
            if len(active)==len(self._mtp.live):
                return
        if not active or not s.has_work:
            return
        # Reuse the scheduler's rotating chunk budget while text and images coexist.
        mixed = (self._vision and self._vision.text_first and self._vision.active and
                 any('visual' not in j.body and 'mtp' not in j.body for j in active.values()))
        p = s.plan_iteration(token_budget=c.max_batch*c.chunk_size, chunk_size=c.chunk_size,
                             mixed_prefill_tokens=2*c.chunk_size if mixed else 0)
        if not p.token_count:
            raise RuntimeError('no hybrid scheduler progress')
        if self._group:
            e.copies = p.copies
        else:
            e.cache.copy_pages(p.copies)
        s.complete_copies(p.copies)
        offsets = {k:j.body['visual'].delta for k,j in active.items() if 'visual' in j.body} if self._vision else {}
        if c.task_sampling:
            keys = [t.request_id for t in p.decode.tasks]
            keys.extend(t.request_id for t in p.prefills if t.sample)
            e.draws = {k:active[k].body['sampler'].device_draw(active[k]) for k in keys
                       if 'sampler' in active[k].body}
        samples = e.decode_batch(p.decode.tasks, offsets)
        if c.task_sampling:
            samples = {k:active[k].unpack(v) for k,v in samples.items()}
        done = s.complete(p.decode, samples)
        # Don't hold completed text tokens behind unrelated image prefills.
        if mixed and p.prefills:
            for key,token in samples.items():
                active[key].publish(token)
            samples.clear()
        for chunk in p.prefills:
            image = active[chunk.request_id].body.get('visual') if self._vision else None
            if image and self._group:
                token=e.visual_chunk(chunk,image)
            else:
                token = image.chunk(chunk, e) if image else e.prefill(chunk)
            if chunk.sample:
                if c.task_sampling:
                    token = active[chunk.request_id].unpack(token)
                samples[chunk.request_id] = token
            done.extend(s.complete_chunk(chunk, token))
        self.counters['batches'] += 1
        self.counters['rows'] += len(p.decode.tasks)+len(p.prefills)
        for key, token in samples.items():
            active[key].publish(token)
        for r in done:
            job = active[r.request_id]
            if 'visual' in job.body:
                self._vision.release(job.body['visual'])
            answer = dict(token_ids=r.generated,text=self.tokenizer.decode(r.generated))
            if 'sampler' in job.body and job.body['sampler'].logprobs is not None:
                answer['logprobs'] = job.body['sampler'].records
            job.finish(answer)
            del active[r.request_id]
