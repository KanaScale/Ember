"""Bounded token streaming and incremental decoding."""
from collections import deque
from queue import Empty
from threading import Condition
import time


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
