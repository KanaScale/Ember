"""Same-host prefill and decode on disjoint worker groups with matching TP."""
from concurrent.futures import Future,ThreadPoolExecutor,CancelledError
from threading import Lock
import time
import uuid
from ember.scheduling.scheduler import Request
from .coordinator import GenerationFuture


class Handoff:
    def __init__(self,engine,ticket,stats=None):
        self.stats = stats
        self.engine,self.ticket = engine,ticket

    def reserve(self,scheduler,request,rows):
        n = self.ticket.size//self.ticket.layout.page_bytes
        while scheduler.blocks.free_count<n:
            if not scheduler._evict_prefix():
                return False
        request.blocks = scheduler.blocks.reserve(request.request_id,n)
        request.processed = len(self.ticket.tokens)
        rows.append(request)
        return True

    def commit(self,scheduler,rows):
        from ember.cache.transfer import dispatch_many
        try:
            start = time.perf_counter_ns()
            dispatch_many(self.engine,[(r.handoff.ticket,r.blocks) for r in rows],True)
            if self.stats is not None:
                self.stats.import_ns += time.perf_counter_ns()-start
                self.stats.import_batches += 1
        except BaseException:
            for r in rows:
                scheduler.blocks.release(r.request_id)
            raise
        finally:
            for r in rows:
                r.handoff.ticket.close()
                del r.handoff


class SplitFuture(Future):
    def __init__(self):
        super().__init__()
        self.lock = Lock()
        self.current = None
        self.stopped = False

    def follow(self,part):
        with self.lock:
            self.current = part
            stop = self.stopped
        if stop:
            part.abort()

    def abort(self):
        with self.lock:
            self.stopped = True
            part = self.current
        if part is not None:
            part.abort()
        return self.cancel() or not self.done()


class SplitServing:
    """The caller owns both engines. One producer streams into batched decode."""
    def __init__(self,prefill,decode,*,reuse_staging=True,handoff_batch=1,assist=False):
        from collections import deque
        if type(handoff_batch) is not int or not 1<=handoff_batch<=decode.config.max_batch:
            raise ValueError('handoff_batch must fit the decode batch')
        self.width = handoff_batch
        from threading import Condition
        self.capacity = Condition()
        blocks = prefill.scheduler.blocks
        self.page = prefill.scheduler.block_size
        self.limit = blocks.physical_capacity or blocks.capacity
        self.free_pages = self.limit
        self.waiting = deque()
        self.local = self.remote = self.local_requests = 0
        self.assist = assist
        self.export_batches = self.import_batches = 0
        if set(prefill.devices)&set(decode.devices) or prefill.kv_layout()!=decode.kv_layout():
            raise ValueError('split serving requires disjoint devices and identical KV layouts')
        if not decode.memory_budget or decode.config.lifetime_admission:
            raise ValueError('decode requires bounded full-request admission')
        self.prefill,self.decode = prefill,decode
        # A dedicated producer can evict idle prefix leaves for the whole
        # chunk. Otherwise a full cache only grants one page per iteration.
        self._expand = prefill.scheduler.graph_stats is None
        if self._expand:
            prefill.scheduler.configure_graph_schedule('pack',())
        # Handoff always owns new pages. Completed decode histories cannot
        # be hit by the next handoff, so release them at retirement.
        self._publish_decode = decode.scheduler.shared_decode_kv
        decode.scheduler.shared_decode_kv = False
        self.config = decode.config
        self._owner = None
        from threading import BoundedSemaphore
        self._slots = BoundedSemaphore(decode.config.max_batch)
        self.tokenizer,self.stop_tokens = prefill.tokenizer,prefill.stop_tokens
        self.producer = ThreadPoolExecutor(1,thread_name_prefix='ember-prefill')
        self.transfers = self.tokens = self.nbytes = 0
        self.prefill_ns = self.export_ns = self.import_ns = 0
        self.staging = None
        if reuse_staging:
            from ember.cache.transfer import Staging
            self.staging = Staging(self.width)
        self.lock = Lock()
        self.pending = set()

    @classmethod
    def from_archive(cls,config,*,devices=None,log_dir=None,profile=False,assist=False):
        from .dp_engine import DataParallelEngine
        pool = DataParallelEngine(config,2,devices=devices,shared_archive=True,
                                  log_dir=log_dir,profile=profile)
        try:
            result = cls(*pool.replicas,assist=assist)
            result._owner = pool
            return result
        except BaseException:
            pool.close()
            raise

    @property
    def state(self):
        return 'ready' if self.prefill.state==self.decode.state=='ready' else 'unavailable'

    def execution_stats(self):
        return dict(state=self.state,split=self.report(),prefill=self.prefill.execution_stats(),
                    decode=self.decode.execution_stats())

    def profile_report(self):
        return dict(execution=self.execution_stats())

    def submit_generation(self,prompt,max_new_tokens=32,*,sink=None,**options):
        if options:
            raise ValueError('split serving supports greedy text generation only')
        submit = self.submit_many if isinstance(prompt,str) else self.submit_token_ids
        return submit([prompt],max_new_tokens,stream_sinks=[sink])[0]

    def _complete(self,outer,part):
        try:
            value = part.result()
        except BaseException as exc:
            outer.set_exception(exc)
        else:
            outer.set_result(value)

    def _assist(self,count):
        # Once decode holds half the capacity, the producer can start a
        # local cohort immediately instead of waiting for the queue to drain.
        return (self.assist and self.remote*2>=self.config.max_batch
                and self.local+count<=self.remote)

    def _produce(self):
        # Single consumer. Only coalesce already queued work, never wait for
        # the second row or hold the producer lock while waiting for capacity.
        if not self.waiting:
            return
        self._slots.acquire()
        rows = []
        pages = 0
        with self.lock:
            while True:
                row = self.waiting[0]
                need = (len(row[1])+row[2]-2)//self.page+1
                if rows and pages+need>self.limit:
                    self._slots.release()
                    break
                self.waiting.popleft()
                if row[0].set_running_or_notify_cancel():
                    rows.append(row)
                    pages += need
                else:
                    self._slots.release()
                if len(rows)>=self.width or not self.waiting or not self._slots.acquire(False):
                    break
            local = self._assist(len(rows))
            if local:
                self.local += len(rows)
            else:
                self.remote += len(rows)
        if not rows:
            return
        # Local generations can outlive the prefill turn. Never pin a
        # partially completed cohort that cannot fit alongside those rows.
        with self.capacity:
            self.capacity.wait_for(lambda:self.free_pages>=pages)
            self.free_pages -= pages
        for out,tokens,count,_,_ in rows:
            n = (len(tokens)+count-2)//self.page+1
            out.add_done_callback(lambda _,n=n:self._release(local,n))
        try:
            if local:
                for out,tokens,count,sink,arrival in rows:
                    task, = self.prefill.submit_token_ids([tokens],count,stream_sinks=[sink],arrival_ns=arrival)
                    self.local_requests += 1
                    out.follow(task)
                    task.add_done_callback(lambda part,o=out:self._complete(o,part))
            else:
                self._forward(rows)
        except BaseException as exc:
            for out,*_ in rows:
                if not out.done() and (not local or out.current is None):
                    out.set_exception(exc)
        finally:
            if not local:
                self._return_pages(pages)

    def _return_pages(self,n):
        with self.capacity:
            self.free_pages += n
            self.capacity.notify()

    def _release(self,local,pages):
        if local:
            self._return_pages(pages)
        with self.lock:
            if local:
                self.local -= 1
            else:
                self.remote -= 1
        self._slots.release()

    def _forward(self,rows):
        a,b = self.prefill,self.decode
        start = time.perf_counter_ns()
        items = []
        for out,tokens,count,sink,arrival in rows:
            request = Request(uuid.uuid4().hex,tokens,1,arrival_ns=arrival)
            request.retain_for_export = count>1
            task = GenerationFuture(a._queue,request.request_id)
            items.append((request,task,None,time.perf_counter() if a.profile else 0.))
        a._enqueue_requests(items)
        tasks = [item[1] for item in items]
        release,keys = [],[]
        for (out,*_),task in zip(rows,tasks):
            out.follow(task)
        pending = []
        for (out,tokens,count,sink,arrival),task in zip(rows,tasks):
            try:
                first = task.result()
                if count>1:
                    release.append(task.request_id)
                token, = first['token_ids']
                if out.stopped:
                    raise CancelledError()
                if sink is not None:
                    sink.put((token,))
                request = Request(uuid.uuid4().hex,tokens,count,generated=[token],
                    eos_token_id=a.stop_tokens.resolve(a.tokenizer.eos_token_id),arrival_ns=arrival)
                if count==1 or token in request.eos_token_ids:
                    out.set_result(first)
                    continue
                pending.append((out,request,sink))
                keys.append((task.request_id,tokens))
            except BaseException as exc:
                out.set_exception(exc)
        self.prefill_ns += time.perf_counter_ns()-start
        if not release:
            return
        start = time.perf_counter_ns()
        tickets = a._diagnostic('kv_ship',keys=keys,pool=self.staging,release=release)
        if not pending:
            return
        self.export_ns += time.perf_counter_ns()-start
        items = []
        try:
            for (out,request,sink),ticket in zip(pending,tickets,strict=True):
                ticket.check(b.kv_layout())
                request.handoff = Handoff(b,ticket,self)
                future = GenerationFuture(b._queue,request.request_id,None)
                future.add_done_callback(lambda _,t=ticket:t.close() if t.ready else None)
                items.append((request,future,sink,time.perf_counter() if b.profile else 0.))
            b._enqueue_requests(items)
        except BaseException:
            for ticket in tickets:
                ticket.close()
            raise
        self.export_batches += 1
        self.transfers += len(items)
        self.tokens += sum(len(t.tokens) for t in tickets)
        self.nbytes += sum(t.size*t.layout.ranks for t in tickets)
        for (out,_,_),(_,future,_,_) in zip(pending,items):
            out.follow(future)
            future.add_done_callback(lambda part,o=out:self._complete(o,part))

    def _retire(self,out):
        with self.lock:
            self.pending.discard(out)

    def submit_token_ids(self,prompts,max_new_tokens=32,*,stream_sinks=None,arrival_ns=None):
        arrival = time.perf_counter_ns() if arrival_ns is None else arrival_ns
        prompts = [tuple(ids) for ids in prompts]
        if max_new_tokens<1 or any(not ids or len(ids)+max_new_tokens-1>min(self.decode.config.max_context,self.limit*self.page)
                                   for ids in prompts):
            raise ValueError('invalid split request length')
        sinks = [None]*len(prompts) if stream_sinks is None else stream_sinks
        if len(sinks)!=len(prompts):
            raise ValueError('stream sink count differs')
        futures = []
        for tokens,sink in zip(prompts,sinks):
            out = SplitFuture()
            out.add_done_callback(self._retire)
            with self.lock:
                self.waiting.append((out,tokens,max_new_tokens,sink,arrival))
                self.producer.submit(self._produce)
                self.pending.add(out)
            futures.append(out)
        return futures

    def submit_many(self,prompts,max_new_tokens=32,**kwargs):
        return self.submit_token_ids([self.tokenizer.encode(p,add_special_tokens=True) for p in prompts],
                                     max_new_tokens,**kwargs)

    def generate(self,prompt,max_new_tokens=32):
        return self.submit_many([prompt],max_new_tokens)[0].result()

    def report(self):
        return dict(transfers=self.transfers,prompt_tokens=self.tokens,bytes=self.nbytes,
                    reused=self.staging.reuses if self.staging else 0,
                    export_batches=self.export_batches,import_batches=self.import_batches,
                    local_requests=self.local_requests,handoff_batch=self.width,assist=self.assist,
                    prefill_s=self.prefill_ns/1e9,export_s=self.export_ns/1e9,import_s=self.import_ns/1e9)

    def close(self):
        from concurrent.futures import wait
        self.producer.shutdown(wait=True)
        with self.lock:
            pending = tuple(self.pending)
        wait(pending)
        self.decode.scheduler.shared_decode_kv = self._publish_decode
        if self._expand:
            self.prefill.scheduler.graph_stats = None
        try:
            if self._owner is not None:
                self._owner.close()
            elif self.staging and self.transfers:
                for engine in (self.prefill,self.decode):
                    if engine.state=='ready':
                        engine._diagnostic('kv_release')
        finally:
            if self.staging:
                self.staging.close()
