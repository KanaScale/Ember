"""Native data parallel replicas using Ember's existing TP worker and scheduler."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import queue
import threading
import time

from .tp_contract import TPConfig, model_identity
from .tp_engine import TensorParallelEngine


def _tokenizer_class():
    from transformers import AutoTokenizer
    return AutoTokenizer


class DataParallelEngine:
    def __init__(self, config: TPConfig, dp_size: int, *, devices=None, log_dir=None, profile=False):
        if dp_size < 2:
            raise ValueError('data parallel execution requires at least two replicas')
        visible = tuple(os.environ.get('CUDA_VISIBLE_DEVICES', '').split(','))
        count = dp_size * config.world_size
        devices = tuple(devices) if devices is not None else visible[:count]
        if (len(devices) != count or len(set(devices)) != count
                or any(not device or device not in visible for device in devices)):
            raise ValueError('DP replicas require distinct allocated visible GPUs')
        self.config, self.dp_size = config, dp_size
        self.device_groups = tuple(tuple(devices[i:i + config.world_size])
                                   for i in range(0, count, config.world_size))
        self.cpu_plans = [None] * dp_size
        if config.worker_cpu_affinity:
            from .worker_affinity import plan_worker_cpus
            global_plan = plan_worker_cpus(devices)
            for index in range(dp_size):
                start = index * config.world_size
                end = start + config.world_size
                self.cpu_plans[index] = {**global_plan,
                    'rank_cpus': global_plan['rank_cpus'][start:end],
                    'gpu_numa_nodes': global_plan['gpu_numa_nodes'][start:end]}
        self.replicas = [None] * dp_size
        self._pending = [0] * dp_size
        self._next = 0
        self._lock = threading.Lock()
        self._state = 'preparing'
        self._failure = None
        self._closing = False
        self._init_pool = None
        self._tokenizer_pool = None
        self.log_dir = Path(log_dir) if log_dir else None
        self.archive = Path(config.archive) if config.archive else None
        started = time.perf_counter()
        try:
            if config.mode == 'save':
                self.archive.mkdir(parents=True, exist_ok=False)
            elif config.mode == 'load':
                self._validate_archive()
            # Resolve the lazy tokenizer import once while replica workers boot.
            self._tokenizer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ember-dp-tokenizer')
            self._tokenizer_future = self._tokenizer_pool.submit(_tokenizer_class)
            # Linux parent-death supervision follows the thread that spawned a
            # TP worker. Keep these launcher threads alive until all replicas close.
            self._init_pool = ThreadPoolExecutor(max_workers=dp_size, thread_name_prefix='ember-dp-init')
            jobs = [self._init_pool.submit(self._start_replica, index, profile)
                    for index in range(dp_size)]
            errors = []
            for index, job in enumerate(jobs):
                try:
                    self.replicas[index] = job.result()
                except BaseException as exc:
                    errors.append(exc)
            if errors:
                raise errors[0]
            self._tokenizer_pool.shutdown(wait=True)
            self._tokenizer_pool = None
            if config.mode == 'save':
                self._commit_archive()
            self.startup_seconds = time.perf_counter() - started
            self._state = 'ready'
        except BaseException:
            self._state = 'failed'
            self._close_replicas()
            if self._init_pool is not None:
                self._init_pool.shutdown(wait=True)
            if self._tokenizer_pool is not None:
                self._tokenizer_pool.shutdown(wait=True)
            raise

    @property
    def state(self):
        if self._state != 'ready':
            return self._state
        return 'ready' if all(replica.state == 'ready' for replica in self.replicas) else 'failed'

    def _archive_for(self, index):
        return str(self.archive / f'dp_{index}') if self.archive else None

    def _start_replica(self, index, profile):
        config = replace(self.config, archive=self._archive_for(index))
        logs = self.log_dir / f'dp_{index}' if self.log_dir else None
        return TensorParallelEngine(config, devices=self.device_groups[index],
                                    cpu_plan=self.cpu_plans[index], log_dir=logs, profile=profile,
                                    tokenizer_class_future=self._tokenizer_future)

    def _manifest(self):
        return {'format': 'ember-dp-v1', 'dp_size': self.dp_size,
                'tp_size': self.config.world_size,
                'identity': {'configuration': self.config.compatibility(),
                             'model': model_identity(self.config.model)},
                'replicas': [
                    {'archive': f'dp_{index}', 'complete_sha256': hashlib.sha256(
                        (self.archive / f'dp_{index}' / 'complete.json').read_bytes()).hexdigest()}
                    for index in range(self.dp_size)]}

    def _commit_archive(self):
        manifest = self._manifest()
        target = self.archive / 'complete.json'
        staging = self.archive / 'complete.json.tmp'
        staging.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        staging.replace(target)

    def _validate_archive(self):
        manifest = json.loads((self.archive / 'complete.json').read_text())
        if manifest != self._manifest():
            raise ValueError('DP archive does not match replica count, model, configuration or rank archives')

    def _choose(self):
        with self._lock:
            if self._closing or self.state != 'ready':
                raise RuntimeError('DP engine is unavailable')
            index = min(range(self.dp_size),
                        key=lambda i: (self._pending[i], (i - self._next) % self.dp_size))
            self._pending[index] += 1
            self._next = (index + 1) % self.dp_size
            return index

    def _submit_one(self, method, prompt, max_new_tokens, sink):
        index = self._choose()
        try:
            future = getattr(self.replicas[index], method)([prompt], max_new_tokens,
                                                            stream_sinks=[sink])[0]
        except BaseException:
            self._complete(index)
            raise
        future.add_done_callback(lambda _: self._complete(index))
        return future

    def _complete(self, index):
        with self._lock:
            self._pending[index] -= 1

    def submit_many(self, prompts, max_new_tokens=32, *, stream_sinks=None):
        prompts = list(prompts)
        if any(not isinstance(prompt, str) or not prompt for prompt in prompts):
            raise ValueError('prompt must be a non-empty string')
        sinks = [None] * len(prompts) if stream_sinks is None else list(stream_sinks)
        if len(sinks) != len(prompts):
            raise ValueError('stream sink count differs')
        return [self._submit_one('submit_many', prompt, max_new_tokens, sink)
                for prompt, sink in zip(prompts, sinks)]

    def submit_token_ids(self, prompts, max_new_tokens=32, *, stream_sinks=None):
        prompts = list(prompts)
        sinks = [None] * len(prompts) if stream_sinks is None else list(stream_sinks)
        if len(sinks) != len(prompts):
            raise ValueError('stream sink count differs')
        return [self._submit_one('submit_token_ids', prompt, max_new_tokens, sink)
                for prompt, sink in zip(prompts, sinks)]

    def generate(self, prompt, max_new_tokens=32):
        return self.submit_many([prompt], max_new_tokens)[0].result()

    def generate_many(self, prompts, max_new_tokens=32):
        return [future.result() for future in self.submit_many(prompts, max_new_tokens)]

    def generate_stream(self, prompt, max_new_tokens=32, *, prompt_token_ids=None):
        sink = queue.SimpleQueue()
        if prompt_token_ids is None:
            future = self.submit_many([prompt], max_new_tokens, stream_sinks=[sink])[0]
        else:
            future = self.submit_token_ids([prompt_token_ids], max_new_tokens,
                                           stream_sinks=[sink])[0]
        future.add_done_callback(lambda _: sink.put(None))

        def events():
            while (tokens := sink.get()) is not None:
                yield list(tokens)
            future.result()
        return events()

    def execution_stats(self):
        with self._lock:
            pending = list(self._pending)
        return {'state': self.state, 'dp_size': self.dp_size,
                'tp_size': self.config.world_size,
                'device_groups': self.device_groups, 'pending': pending,
                'replicas': [replica.execution_stats() for replica in self.replicas]}

    def profile_report(self):
        return {'startup_seconds': self.startup_seconds, 'dp_size': self.dp_size,
                'device_groups': self.device_groups,
                'replicas': [replica.profile_report() for replica in self.replicas]}

    def _close_replicas(self):
        active = [replica for replica in self.replicas if replica is not None]
        if not active:
            return
        with ThreadPoolExecutor(max_workers=len(active), thread_name_prefix='ember-dp-close') as pool:
            jobs = [pool.submit(replica.close) for replica in active]
            errors = [job.exception() for job in jobs]
        if any(errors):
            self._failure = next(error for error in errors if error)

    def close(self):
        with self._lock:
            if self._closing:
                return
            self._closing = True
            self._state = 'draining'
        self._close_replicas()
        if self._init_pool is not None:
            self._init_pool.shutdown(wait=True)
        self._state = 'closed' if self._failure is None else 'failed'
        if self._failure:
            raise RuntimeError('DP replica failed during shutdown') from self._failure
