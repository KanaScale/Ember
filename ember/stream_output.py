"""Bounded cumulative SSE updates. No producer ever waits on a client socket."""
from bisect import bisect_left
from collections import Counter, deque
from queue import Empty
from threading import Condition, Lock
import time


class Metrics:
    bounds = (.001,.0025,.005,.01,.025,.05,.1,.25,.5,1.,2.5,5.,10.,30.)
    def __init__(self):
        self.lock = Lock()
        self.series = Counter()
        self.values = Counter(cancelled_total=0, requests_total=0, errors_total=0, in_flight=0, prompt_tokens_total=0,
                              output_tokens_total=0, request_seconds_sum=0., timeouts_total=0,
                              disconnects_total=0, rejected_total=0, coalesced_updates_total=0,
                              pending_updates=0, write_timeouts_total=0, incremental_tokens_total=0)
        self.bins = {k:[0]*(len(self.bounds)+1) for k in
                     ('queue_seconds','first_token_seconds','tpot_seconds','stream_write_seconds')}

    def add(self, **values):
        with self.lock:
            self.values.update(values)

    def observe(self, key, seconds):
        with self.lock:
            self.bins[key][bisect_left(self.bounds,seconds)] += 1
            self.values[key+'_sum'] += seconds
            self.values[key+'_count'] += 1

    def finish(self, record):
        outcome,task = record.outcome,record.task
        with self.lock:
            c = self.values
            c['in_flight'] -= 1
            c['request_seconds_sum'] += time.monotonic()-record.started
            c['prompt_tokens_total'] += record.prompt
            c['output_tokens_total'] += record.output
            if outcome!='ok':
                c['errors_total'] += 1
            counter = {'rejected':'rejected_total','timeout':'timeouts_total',
                       'disconnect':'disconnects_total','cancelled':'cancelled_total'}.get(outcome)
            if counter:
                c[counter] += 1
            # The label sets consist only of server-defined enums and local DP slots.
            self.series[f'completed_total{{task="{task}",outcome="{outcome}"}}'] += 1
            if record.reason:
                self.series[f'waits_total{{task="{task}",reason="{record.reason}"}}'] += 1
            if record.cache is not None:
                hit = 'hit' if record.cache else 'miss'
                self.series[f'prefix_total{{task="{task}",result="{hit}"}}'] += 1
                self.series[f'cached_tokens_total{{task="{task}"}}'] += record.cache
            if record.replica is not None:
                slot,generation = record.replica
                self.series[f'last_replica_generation{{replica="{slot}"}}'] = generation
                self.series[f'replica_requests_total{{replica="{slot}"}}'] += 1
            if record.release is not None:
                self.series['last_release_number'] = record.release

    def render(self):
        with self.lock:
            lines = [f'ember_v1_{k} {v}\n' for k,v in self.values.items()]
            lines.extend(f'ember_http_{k} {v}\n' for k,v in self.series.items())
            for k,counts in self.bins.items():
                cumulative = 0
                for le, n in zip((*self.bounds,'+Inf'),counts):
                    cumulative += n
                    lines.append(f'ember_v1_{k}_bucket{{le="{le}"}} {cumulative}\n')
                for suffix in ('_sum','_count'):
                    if k+suffix not in self.values:
                        lines.append(f'ember_v1_{k}{suffix} 0\n')
        return ''.join(lines).encode()


class RequestRecord:
    """One terminal outcome per HTTP inference request, even after SSE headers."""
    def __init__(self,metrics,path):
        self.metrics = metrics
        self.started = time.monotonic()
        self.task = {'/v1/embeddings':'embed','/v1/rerank':'rerank',
                     '/v1/chat/completions':'chat'}.get(path,'generate')
        self.outcome = 'ok'
        self.prompt = self.output = 0
        self.cache = self.reason = self.release = self.replica = None
        metrics.add(requests_total=1,in_flight=1)

    def blocked(self,reason):
        if self.reason is None:
            self.reason = reason

    def fail(self,exc):
        from concurrent.futures import CancelledError
        if self.outcome!='ok':
            return
        if isinstance(exc,BlockingIOError):
            self.outcome = 'rejected'
            self.blocked(getattr(exc,'budget','admission'))
        elif isinstance(exc,TimeoutError):
            self.outcome = 'timeout'
        elif isinstance(exc,ConnectionError):
            self.outcome = 'disconnect'
        elif isinstance(exc,CancelledError):
            self.outcome = 'cancelled'
        else:
            self.outcome = 'error'

    def bind(self,engine):
        release = getattr(engine,'release_id',None)
        if release:
            seq = str(release).rpartition('@')[-1]
            if seq.isdecimal():
                self.release = int(seq)
        if getattr(getattr(engine,'config',None),'task',None)=='hybrid':
            self.task = 'hybrid'


class StreamBuffer:
    def __init__(self, metrics=None, capacity=8):
        self.condition = Condition()
        self.items = deque(maxlen=capacity)
        self.metrics = metrics
        self.closed = False

    def put(self, ids):
        with self.condition:
            if ids is None:
                self.closed = True
            elif not self.closed:
                full = len(self.items)==self.items.maxlen
                # Each entry covers every token so far. Drop only superseded snapshots.
                self.items.append(ids)
                if self.metrics:
                    self.metrics.add(coalesced_updates_total=int(full),pending_updates=int(not full))
            self.condition.notify()

    def get(self, timeout=None):
        with self.condition:
            if not self.condition.wait_for(lambda:self.items or self.closed, timeout):
                raise Empty
            if not self.items:
                return None
            if self.metrics:
                self.metrics.add(pending_updates=-1)
            return self.items.popleft()

    def discard(self):
        with self.condition:
            self.closed = True
            if self.metrics:
                self.metrics.add(pending_updates=-len(self.items))
            self.items.clear()
            self.condition.notify_all()


class Observation:
    def __init__(self, metrics, started, queue, record=None):
        self.http_record = record
        self.metrics, self.started, self.queue = metrics, started, queue
        self.queued = time.monotonic()
        self.first = None
        self.last = None
        self.tokens = 0

    def admitted(self):
        self.metrics.observe('queue_seconds',time.monotonic()-self.queued)

    def get(self,timeout=None):
        return self.queue.get(timeout=timeout)

    def put(self, ids):
        if ids is None:
            return self.done(None)
        self.last = time.monotonic()
        if self.first is None:
            self.first = self.last
            self.metrics.observe('first_token_seconds',self.first-self.started)
        self.tokens = len(ids)
        if self.http_record is not None:
            self.http_record.output = self.tokens
        if self.queue is not None:
            self.queue.put(ids)

    def done(self, future):
        if self.tokens>1:
            self.metrics.observe('tpot_seconds',(self.last-self.first)/(self.tokens-1))
        if self.queue is not None:
            self.queue.put(None)


class IncrementalText:
    def __init__(self, tokenizer, metrics):
        self.tokenizer, self.metrics = tokenizer, metrics
        self.backend = getattr(tokenizer,'backend_tokenizer',None) or getattr(tokenizer,'tokenizer',None)
        self.consumed = 0
        self.text = ''
        self.decoder = None
        if self.backend is not None:
            try:
                from tokenizers import Tokenizer
                from tokenizers.decoders import DecodeStream
                if isinstance(self.backend,Tokenizer):
                    self.decoder = DecodeStream(skip_special_tokens=True)
            except ImportError:
                pass

    def update(self, ids):
        if self.decoder is None:
            return self.tokenizer.decode(ids,skip_special_tokens=True).rstrip('\ufffd')
        for token in ids[self.consumed:]:
            self.text += self.decoder.step(self.backend,token) or ''
        self.metrics.add(incremental_tokens_total=len(ids)-self.consumed)
        self.consumed = len(ids)
        return self.text.rstrip('\ufffd')
