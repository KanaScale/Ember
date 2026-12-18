"""DP publication barrier. Requests pin an immutable physical alias until completion."""
from collections import Counter
from threading import Lock
from .adapter_control import change


class Versions:
    def __init__(self, replicas):
        self.replicas = replicas
        self.lock, self.edit = Lock(), Lock()
        self.active = {k:k for k in (replicas[0]._adapters or {})}
        self.pins = Counter()
        self.retired = set()
        self.revision = 0

    def submit(self, alias, dispatch):
        with self.lock:
            if not isinstance(alias,str) or alias not in self.active:
                raise ValueError('unknown LoRA adapter')
            key = self.active[alias]
            self.pins[key] += 1
        def release(_):
            with self.lock:
                self.pins[key] -= 1
                if not self.pins[key]:
                    del self.pins[key]
        try:
            future = dispatch(key)
        except BaseException:
            release(None)
            raise
        future.add_done_callback(release)
        return future

    def _collect(self):
        with self.lock:
            free = self.retired.difference(self.pins)
        for key in free:
            change(self.replicas,key,None)
            with self.lock:
                self.retired.remove(key)

    def collect(self):
        with self.edit:
            self._collect()

    def publish(self, alias, directory, replace=False):
        if not isinstance(alias,str) or not alias or alias.startswith('@ember/'):
            raise ValueError('invalid LoRA alias')
        with self.edit:
            self._collect()
            with self.lock:
                old = self.active.get(alias)
                if directory is None:
                    if old is None:
                        raise ValueError('unknown LoRA adapter')
                    if self.pins[old]:
                        raise ValueError('LoRA adapter is in use')
                    del self.active[alias]
                elif replace != (old is not None):
                    raise ValueError('unknown adapter for replacement' if replace else 'LoRA adapter already loaded')
            if directory is None:
                try:
                    rows = change(self.replicas,old,None)
                except BaseException:
                    with self.lock:
                        self.active[alias] = old
                    raise
            else:
                key = f'@ember/{self.revision+1}/{alias}'
                rows = change(self.replicas,key,directory)
                if len({(r['digest'],r['slot']) for r in rows}) != 1:
                    change(self.replicas,key,None)
                    raise RuntimeError('replicas disagree on the new LoRA version')
                with self.lock:
                    self.active[alias] = key
                    if old is not None:
                        self.retired.add(old)
            self.revision += 1
            return [dict(row,alias=alias,revision=self.revision) for row in rows]

    def report(self):
        with self.lock:
            return dict(active=dict(self.active),pins=dict(self.pins),retired=sorted(self.retired),
                        revision=self.revision)
