"""Opt-in version routing above local replica pools and resident TP runtimes."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition,Lock


@dataclass
class _Release:
    engine: object
    close: object
    devices: frozenset
    number: int
    build: object
    probe: object
    pins: int = 0
    fault: str | None = None

    @property
    def healthy(self):
        return not self.fault and self.engine.state=='ready'


class ReleasePool:
    """Publish only warmed generations. A dispatched request is never retried."""
    def __init__(self):
        self._cv = Condition()
        self._edit = Lock()
        self._entries = {}
        self._active = self._previous = None
        self._sequence = self._fallbacks = 0
        self._closed = False
        self._canary = None
        self._percent = self._ticket = self._diverted = self._repairs = 0
        # Linux child supervision follows the launching thread's lifetime.
        self._launcher = ThreadPoolExecutor(1,thread_name_prefix='ember-release')

    def stage_resident(self, name, config, devices, probe, *, log_dir=None, **options):
        from .resident import ResidentRuntime
        def build():
            runtime = ResidentRuntime(devices=devices,log_dir=log_dir)
            try:
                runtime.prepare()
                return runtime.load(config,**options),runtime.close
            except BaseException:
                runtime.close()
                raise
        return self.stage(name,devices,build,probe)

    def stage_replicas(self, name, config, devices, probe, **options):
        from .replica_pool import ReplicaPool
        def build():
            engine = ReplicaPool(config,len(devices)//config.world_size,devices=devices,**options)
            return engine,engine.close
        return self.stage(name,devices,build,probe)

    def stage(self, name, devices, build, probe):
        group = frozenset(map(str,devices))
        if not name or not group or len(group)!=len(devices):
            raise ValueError('expected a release name and distinct devices')
        with self._edit:
            with self._cv:
                if self._closed or name in self._entries or any(
                        group & r.devices for r in self._entries.values()):
                    raise ValueError('release name or device group unavailable')
                self._sequence += 1
                number = self._sequence
            return self._prepare(name,group,number,build,probe)

    def _prepare(self,name,group,number,build,probe):
        engine,close = self._launcher.submit(build).result()
        try:
            engine.release_id = f'{name}@{number}'
            if not probe(engine) or engine.state!='ready':
                raise ValueError('candidate readiness probe failed')
            with self._cv:
                self._entries[name] = _Release(engine,close,group,number,build,probe)
            return number
        except BaseException:
            close()
            raise

    def canary(self,name,percent):
        """Route a deterministic fraction of new requests to a warmed generation."""
        with self._cv:
            if type(percent) is not int or not 0<=percent<=100:
                raise ValueError('expected integer percentage')
            if self._closed or self._active is None or (percent and (
                    name not in self._entries or name==self._active or not self._entries[name].healthy)):
                raise RuntimeError('no available candidate')
            self._canary=name if percent else None
            self._percent=percent

    @staticmethod
    def _stop(r):
        try:
            r.close()
        except RuntimeError:
            # A failed DistributedEngine reports its original fault again on close.
            if not getattr(r.engine,'_failure',None) or any(
                    p.poll() is None for p in getattr(r.engine,'_processes',())):
                raise

    def repair(self,name):
        """Rebuild on the original devices. Never replay an interrupted stream."""
        with self._edit:
            with self._cv:
                r=self._entries[name]
                if self._closed or r.healthy:
                    raise RuntimeError('repair requires a failed generation')
                r.fault='repairing'
                if name==self._canary:
                    self._canary,self._percent=None,0
                if name==self._active and self._previous and self._entries[self._previous].healthy:
                    self._switch(self._previous)
                    self._fallbacks+=1
                self._cv.wait_for(lambda:not r.pins)
                self._sequence+=1
                number=self._sequence
            try:
                self._stop(r)
                r.close=lambda:None  # A failed probe can be retried without closing the old engine twice.
                result=self._prepare(name,r.devices,number,r.build,r.probe)
            except BaseException:
                with self._cv:
                    r.fault='repair failed'
                raise
            with self._cv:
                self._repairs+=1
            return result

    def _switch(self, name):
        if self._closed or name not in self._entries or not self._entries[name].healthy:
            raise RuntimeError('release is unavailable')
        self._canary,self._percent=None,0
        if name!=self._active:
            self._previous,self._active = self._active,name

    def publish(self, name):
        with self._cv:
            self._switch(name)

    def quarantine(self,name,reason):
        """Prevent new dispatch after a failed health check. Never replay old work."""
        with self._cv:
            self._entries[name].fault = str(reason) or 'unhealthy'

    def profile_report(self):
        with self.request_engine() as engine:
            return engine.profile_report()

    def rollback(self):
        with self._cv:
            self._switch(self._previous)
            return self._active

    def _pin(self,route_key=None):
        with self._cv:
            if self._closed or self._active is None:
                raise RuntimeError('no serving generation')
            if not self._entries[self._active].healthy:
                self._switch(self._previous)
                self._fallbacks += 1
            release = self._entries[self._active]
            if self._canary:
                candidate=self._entries[self._canary]
                if not candidate.healthy:
                    self._canary,self._percent=None,0
                    self._fallbacks+=1
                else:
                    if route_key is None:
                        self._ticket=(self._ticket+37)%100
                        slot=self._ticket
                    else:
                        from hashlib import blake2b
                        slot=int.from_bytes(blake2b(str(route_key).encode(),digest_size=8).digest(),'big')%100
                    if slot<self._percent:
                        release=candidate
                        self._diverted+=1
            release.pins += 1
            return release

    def _unpin(self, release):
        with self._cv:
            release.pins -= 1
            if not release.pins:
                self._cv.notify_all()

    @contextmanager
    def request_engine(self, *, optional=False,route_key=None):
        # Pin before parsing/tokenization and through the last HTTP write.
        try:
            release = self._pin(route_key)
        except RuntimeError:
            if not optional:
                raise
            yield None
            return
        try:
            yield release.engine
        finally:
            self._unpin(release)

    def _dispatch(self, method, *args, **kwargs):
        release = self._pin(kwargs.pop('route_key',None))
        try:
            future = getattr(release.engine,method)(*args,**kwargs)
        except BaseException:
            self._unpin(release)
            raise
        future.release_number = release.number
        future.add_done_callback(lambda _: self._unpin(release))
        return future

    def submit_generation(self,*args,**kwargs):
        return self._dispatch('submit_generation',*args,**kwargs)

    def submit_images(self,*args,**kwargs):
        return self._dispatch('submit_images',*args,**kwargs)

    def generate(self,*args,**kwargs):
        return self.submit_generation(*args,**kwargs).result()

    @property
    def state(self):
        with self._cv:
            if self._closed:
                return 'closed'
            return ('ready' if any(k in self._entries and self._entries[k].healthy
                                   for k in (self._active,self._previous)) else 'unavailable')

    def execution_stats(self):
        with self._cv:
            return dict(active=self._active,previous=self._previous,fallbacks=self._fallbacks,
                        canary=self._canary,percent=self._percent,diverted=self._diverted,repairs=self._repairs,
                        generations={k:dict(number=r.number,pending=r.pins,state=r.engine.state,fault=r.fault,
                                            devices=sorted(r.devices)) for k,r in self._entries.items()})

    def retire(self, name):
        with self._edit:
            with self._cv:
                if name==self._active:
                    raise ValueError('switch away from the active generation first')
                if name==self._canary:
                    self._canary,self._percent=None,0
                r = self._entries.pop(name)
                if self._previous==name:
                    self._previous = None
                self._cv.wait_for(lambda:not r.pins)
            self._stop(r)

    def close(self):
        from contextlib import ExitStack
        with self._edit:
            with self._cv:
                self._closed = True
                self._cv.wait_for(lambda:not any(r.pins for r in self._entries.values()))
                entries,self._entries = self._entries,{}
            with ExitStack() as stack:
                stack.callback(self._launcher.shutdown)
                for r in entries.values():
                    stack.callback(self._stop,r)
