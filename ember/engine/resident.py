"""Model-independent TP workers and bounded retention of inactive graph images."""
from collections import OrderedDict
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import threading
import time

from ember.distributed.worker_group import WorkerGroup
from .coordinator import DistributedEngine
from .deployment import deployment_identity, load_plan
from ember.distributed.topology import ParallelTopology


def _key(config, identity, plan, attention):
    # Model and archive paths, scheduling options and rank manifests all
    # participate. A changed image gets a different group, never stale graphs.
    data = (asdict(config), identity, asdict(plan), attention)
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _preload_tokenizer():
    # Same dense tokenizer import as the normal CPU coordinator. No model file.
    from transformers import Qwen2Tokenizer
    return Qwen2Tokenizer


class _Slot(WorkerGroup):
    def __init__(self, devices, timeout, log_dir):
        self.devices, self.timeout = devices, timeout
        self._temporary = tempfile.TemporaryDirectory(prefix='ember-resident-')
        self.log_dir = Path(tempfile.mkdtemp(prefix='ember-slot-', dir=log_dir))
        self._connections, self._processes, self._logs = [], [], []
        self.receipts = []
        self.key = None
        started = time.perf_counter()
        try:
            self.rendezvous = self._spawn_workers('load', len(devices), timeout)
            self._send_all(dict(op='prepare', world_size=len(devices), timeout=timeout, rendezvous=self.rendezvous))
            self.receipts = self._receive_all(timeout)
            if any(r['state'] != 'warm' for r in self.receipts):
                raise RuntimeError('incomplete resident preparation')
            self.prepare_seconds = time.perf_counter() - started
        except BaseException:
            self.stop(graceful=False)
            raise

    def stop(self, *, graceful=True):
        try:
            if graceful and all(p.poll() is None for p in self._processes):
                self._send_all(dict(op='close'))
                self._receive_all(self.timeout)
                for p in self._processes:
                    p.wait(timeout=5)
        finally:
            self._stop_workers()
            self._temporary.cleanup()


class ResidentRuntime:
    """Own the GPU group across LOAD calls. Each activation gets a fresh scheduler.

    prepare() creates workers without a model, even before the target is known.
    prepare_image(config) restores a graph set without reading any shard.
    load(config) drains the previous engine if necessary. unload() keeps a
    compatible image parked with no weight or KV backing. max_images counts
    active and parked images. A separately prepared standby is opt-in.
    """

    def __init__(self, devices=None, *, timeout=180, log_dir=None, max_images=1, idle_budget_mib=None):
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
        selected = visible if devices is None else tuple(map(str, devices))
        if len(selected) < 2:
            raise ValueError('resident TP needs at least two visible GPUs')
        self.devices, = ParallelTopology(1, len(selected)).device_groups(visible, selected)
        if max_images < 1 or (idle_budget_mib is not None and idle_budget_mib < 0):
            raise ValueError('invalid resident capacity')
        self.timeout, self.log_dir = timeout, log_dir
        self.max_images, self.idle_budget_mib = max_images, idle_budget_mib
        self._lock = threading.RLock()
        self._parked = OrderedDict()
        self._spare = self._current = self.engine = None
        self.closed = False

    def _check(self):
        if self.closed:
            raise RuntimeError('resident runtime is closed')

    def prepare(self):
        """Preload common libraries and establish the rank group, without a checkpoint."""
        with self._lock:
            self._check()
            if self._spare is None:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(1, thread_name_prefix='ember-tokenizer') as pool:
                    tokenizer = pool.submit(_preload_tokenizer)
                    self._spare = _Slot(self.devices, self.timeout, self.log_dir)
                    try:
                        tokenizer.result()
                    except BaseException:
                        self._spare.stop()
                        self._spare = None
                        raise
            return self._spare.receipts

    def _check_load(self, config):
        self._check()
        if config.mode != 'load' or config.world_size != len(self.devices):
            raise ValueError('LOAD must match the resident TP group')

    def _fresh_slot(self, key):
        capacity = self.max_images - int(self._current is not None)
        if not capacity:
            raise RuntimeError('no room beside active image; unload it or increase max_images')
        while len(self._parked) >= capacity:
            self._parked.popitem(last=False)[1].stop()
        self.prepare()
        slot, self._spare = self._spare, None
        slot.key = key
        return slot

    def prepare_image(self, config):
        """Restore and park an image at generation zero, without a tokenizer or scheduler."""
        with self._lock:
            self._check_load(config)
            identity = deployment_identity(config)
            plan, attention = load_plan(config, identity)
            if not (plan.images and config.elastic_kv and config.prefill_graphs and
                    config.prefill_decode_overlap and config.uses_init_plan):
                raise ValueError('prepare_image needs an elastic TP execution image with prefill graphs')
            key = _key(config, identity, plan, attention)
            if self._current is not None and key == self._current.key:
                raise RuntimeError('image already active')
            if key in self._parked:
                self._parked.move_to_end(key)
                return self._parked[key].receipts
            slot = self._fresh_slot(key)
            try:
                slot._send_all(dict(op='prepare_image', config=asdict(config), identity=identity,
                                    group_plan=plan, saved_attention=attention, replica_group=None,
                                    rendezvous=slot.rendezvous))
                ranks = slot._receive_all(config.timeout)
                if len(ranks) != config.world_size or any(
                        r['state'] != 'prepared' or r['rank'] != i or r['weight']['generation'] or
                        r['weight']['resident_bytes'] or r['kv_bytes'] or r['scratch']['resident_bytes']
                        for i, r in enumerate(ranks)):
                    raise RuntimeError('incomplete image preparation')
            except BaseException:
                slot.stop(graceful=False)
                raise
            slot.receipts = ranks
            self._parked[key] = slot
            if self.idle_budget_mib is not None:
                self._trim()
                if key not in self._parked:
                    raise RuntimeError('prepared image exceeds idle budget')
            return ranks

    def _acquire(self, engine):
        key = _key(engine.config, engine.identity, engine.group_plan, engine.saved_attention)
        slot = self._parked.pop(key, None)
        if slot is None:
            slot = self._fresh_slot(key)
            mode = 'warm'
        else:
            mode = 'activate' if slot.receipts[0]['state'] == 'prepared' else 'resume'
        self._current = slot
        engine._processes, engine._connections, engine._logs = slot._processes, slot._connections, slot._logs
        engine.log_dir = slot.log_dir
        engine.startup_stages.update(resident=mode,
                                     worker_pids=[p.pid for p in slot._processes],
                                     preparation_seconds=slot.prepare_seconds)
        return slot.rendezvous

    def load(self, config, *, tokenizer=None, profile=False, lora=None, lora_adapters=None, initial_request=None,
             initial_requests=()):
        with self._lock:
            self._check_load(config)
            self.unload()
            try:
                self.engine = DistributedEngine(config, devices=self.devices, tokenizer=tokenizer,
                                                profile=profile, _resident=self, lora=lora, lora_adapters=lora_adapters,
                                                initial_request=initial_request, initial_requests=initial_requests)
            except BaseException:
                if self._current is not None:
                    self._current.stop(graceful=False)
                    self._current = None
                raise
            return self.engine

    def unload(self, *, retain=True):
        with self._lock:
            if self.engine is None:
                return []
            engine, slot = self.engine, self._current
            self.engine = self._current = None
            engine._park_on_close = retain
            try:
                engine.close()
            except BaseException:
                slot.stop(graceful=False)
                raise
            if engine.parked is None:
                slot.stop(graceful=False)
                return []
            slot.receipts = engine.parked
            # Old request handles must no longer own any of the rank pipes.
            engine._processes, engine._connections, engine._logs = [], [], []
            if not retain:
                slot.stop()
            else:
                self._parked[slot.key] = slot
                if self.idle_budget_mib is not None:
                    self._trim()
            return slot.receipts

    def _trim(self):
        # Enforce the per-GPU idle budget using measured live device occupancy,
        # including other retained images. Recheck after each LRU eviction.
        while self._parked:
            slot = next(reversed(self._parked.values()))
            slot._send_all(dict(op='memory'))
            if max(r['used_bytes'] for r in slot._receive_all(self.timeout)) <= self.idle_budget_mib * 2**20:
                break
            self._parked.popitem(last=False)[1].stop()

    def close(self):
        with self._lock:
            if self.closed:
                return
            self.closed = True
            try:
                self.unload(retain=False)
            finally:
                from contextlib import ExitStack
                with ExitStack() as stack:
                    if self._spare is not None:
                        stack.callback(self._spare.stop)
                        self._spare = None
                    while self._parked:
                        stack.callback(self._parked.popitem()[1].stop)

    def __enter__(self):
        self.prepare()
        return self

    def __exit__(self, *exc):
        self.close()
