"""HTTP request accounting shared by all endpoints."""
from bisect import bisect_left
from collections import Counter
from threading import Lock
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
