"""Independent local TP groups. Drain before removal and repair from a verified archive."""
from threading import Event,Lock,Thread

from .dp_engine import DataParallelEngine


class ReplicaPool(DataParallelEngine):
    """A LOAD-only pool. Surviving replicas serve throughout a membership change.

    In-flight requests on a failed replica fail explicitly, never silently
    replayed after the client may have received output.
    """
    def __init__(self,config,dp_size,*,devices=None,log_dir=None,profile=False,cache_aware=True):
        if config.mode!='load' or getattr(config,'lora_graph',None):
            raise ValueError('elastic replicas require an immutable LOAD archive')
        self._target = dp_size
        self._profile = profile
        self._maintenance = Lock()
        self._stop = Event()
        self._changed = Event()
        self._retired = set()
        self._generations = [0]*dp_size
        self._repairs = [0]*dp_size
        self._errors = {}
        super().__init__(config,dp_size,devices=devices,log_dir=log_dir,profile=profile,
                         cache_aware=cache_aware,shared_archive=True)
        self._monitor = Thread(target=self._watch,name='ember-replica-watch',daemon=True)
        self._monitor.start()

    def _available(self):
        return tuple(i for i in range(self._target)
                     if i not in self._retired and self.replicas[i].state=='ready')

    @property
    def state(self):
        if self._state!='ready':
            return self._state
        return 'ready' if self._available() else 'recovering'

    def _complete(self,index,charge=0):
        super()._complete(index,charge)
        if self._pending[index]==0:
            self._changed.set()

    def _drain(self,index):
        while self._pending[index]:
            self._changed.wait(.1)
            self._changed.clear()
        old = self.replicas[index]
        try:
            old.close()
        except RuntimeError:
            if old.state!='failed':
                raise
        if any(p.poll() is None for p in old._processes):
            raise RuntimeError('previous worker still owns the device')

    def _replace(self,index,repair):
        with self._lock:
            self._retired.add(index)
        self._drain(index)
        if self._stop.is_set():
            return
        self._generations[index] += 1
        new = self._init_pool.submit(self._start_replica,index,self._profile,None).result()
        if new.layout!=self.layout:
            new.close()
            raise ValueError('replacement worker layout changed')
        new.tokenizer.eos_token_id = self.replicas[index].tokenizer.eos_token_id
        with self._lock:
            self.replicas[index] = new
            if index==0:
                self._vision = getattr(new,'_vision',None)
            self._retired.discard(index)
            self._errors.pop(index,None)
            self._repairs[index] += int(repair)

    def resize(self,size):
        """Use a prefix of the assigned device groups. Never move an active request."""
        if type(size) is not int or not 1<=size<=self.dp_size:
            raise ValueError('replica count outside assigned device groups')
        with self._maintenance:
            if self._stop.is_set():
                raise RuntimeError('pool is closing')
            previous = self._target
            if size<previous:
                with self._lock:
                    self._target = size
                    self._retired.update(range(size,previous))
                for i in range(size,previous):
                    self._drain(i)
            while self._target<size:
                self._replace(self._target,False)
                with self._lock:
                    self._target += 1
        return self.membership()

    def _watch(self):
        while not self._stop.wait(.1):
            with self._maintenance:
                for i in range(self._target):
                    if self._stop.is_set():
                        return
                    replica = self.replicas[i]
                    failed = replica.state=='failed' or (self._hybrid and
                              any(p.poll() is not None for p in replica._processes))
                    if failed and i not in self._errors:
                        try:
                            self._replace(i,True)
                        except Exception as exc:
                            # Quarantine failed restarts. Keep healthy groups available.
                            with self._lock:
                                self._errors[i] = str(exc)

    def membership(self):
        with self._lock:
            return dict(target=self._target,ready=list(self._available()),
                        pending=list(self._pending),generations=list(self._generations),
                        repairs=list(self._repairs),errors=dict(self._errors))

    def execution_stats(self):
        return dict(super().execution_stats(),membership=self.membership())

    def close(self):
        self._stop.set()
        self._monitor.join()
        with self._maintenance:
            super().close()
