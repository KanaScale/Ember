"""Native data parallel replicas using the shared worker group and scheduler."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import queue
import threading
import tempfile
import time

from ember.execution.startup import startup_overlap, tokenizer_class as _tokenizer_class
from ember.distributed.config import ParallelConfig, model_identity
from .coordinator import DistributedEngine
from ember.scheduling.generation import TokenStream
from ember.distributed.topology import ParallelTopology


class DataParallelEngine:
    _versions = None
    _router = None
    _shared_archive = False

    def __init__(self, config: ParallelConfig, dp_size: int, *, devices=None, log_dir=None, profile=False, lora=None, lora_adapters=None,
                 cache_aware=False, shared_archive=False):
        if dp_size < 2:
            raise ValueError('data parallel execution requires at least two replicas')
        visible = tuple(os.environ.get('CUDA_VISIBLE_DEVICES', '').split(','))
        self.config, self.dp_size = config, dp_size
        if shared_archive and config.mode!='load':
            raise ValueError('a shared rank archive requires LOAD')
        self._shared_archive = shared_archive
        if cache_aware:
            from .routing import CacheRouter
            self._router = CacheRouter(dp_size)
        self._lora_directory = lora
        self._lora_adapters = lora_adapters
        self._hybrid = getattr(config,'task',None)=='hybrid'
        if self._hybrid and (not shared_archive or config.tp_size<2):
            raise ValueError('hybrid replicas require a shared TP LOAD archive')
        placement = (ParallelTopology(dp_size,config.tp_size) if self._hybrid else
                     ParallelTopology.from_config(config, dp_size))
        self.device_groups = placement.device_groups(visible, devices)
        self.cpu_plans = (placement.cpu_plans(self.device_groups) if not self._hybrid and config.worker_cpu_affinity
                          else (None,) * dp_size)
        self.replicas = [None] * dp_size
        self._gather = False
        self._gather_reason = 'not loading a replica archive'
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
            elif config.mode == 'load' and not shared_archive:
                self._validate_archive()
            store = tempfile.TemporaryDirectory(prefix='ember-load-') if self._gather else None
            # A DP group serves the same checkpoint in one CPU coordinator.
            if not self._hybrid:
                self._overlap = startup_overlap(config)
                self._tokenizer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ember-dp-tokenizer')
                self._tokenizer_future = self._tokenizer_pool.submit(
                    _tokenizer_class, config.model if self._overlap else None)
            # Linux parent-death supervision follows the thread that spawned a
            # distributed worker. Keep these launcher threads alive until all replicas close.
            self._init_pool = ThreadPoolExecutor(max_workers=dp_size, thread_name_prefix='ember-dp-init')
            jobs = [self._init_pool.submit(self._start_replica, index, profile, store)
                    for index in range(dp_size)]
            errors = []
            for index, job in enumerate(jobs):
                try:
                    self.replicas[index] = job.result()
                except BaseException as exc:
                    errors.append(exc)
            if store is not None:
                store.cleanup()
            if errors:
                raise errors[0]
            self.layout = self.replicas[0].layout
            self._vision = getattr(self.replicas[0], "_vision", None)
            if any(replica.layout != self.layout for replica in self.replicas[1:]):
                raise ValueError('DP replicas must agree on the worker layout')
            if lora_adapters and len({tuple((k,p['digest']) for k,p in r._adapters.items())
                                      for r in self.replicas}) != 1:
                raise ValueError('DP replicas loaded different adapter banks')
            self._versions = None
            if not self._hybrid and config.lora_graph:
                from ember.weights.adapter_versions import Versions
                self._versions = Versions(self.replicas)
            if lora is not None and len({r._lora['digest'] for r in self.replicas}) != 1:
                raise ValueError('DP replicas loaded different LoRA plans')
            if self._tokenizer_pool:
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
        if self._shared_archive:
            return str(self.archive)
        return str(self.archive / f'dp_{index}') if self.archive else None

    def _start_replica(self, index, profile, store):
        config = replace(self.config, archive=self._archive_for(index))
        if self._hybrid:
            from ember.distributed.text_worker import TextWorker
            from ember.distributed.layout import GroupLayout
            worker = TextWorker(config,devices=self.device_groups[index])
            worker.layout = GroupLayout(config.tp_size,config.tp_size,1,1,'tensor','shared',
                                        config.max_batch,config.max_batch)
            worker._processes = worker._group._processes
            if getattr(self,'_generations',None) and self._generations[index]:
                try:
                    worker.submit_generation([1],1).result(30)
                except BaseException:
                    worker.close()
                    raise
            return worker
        logs = self.log_dir / f'dp_{index}' if self.log_dir else None
        generation = getattr(self,'_generations',None)
        if logs and generation and generation[index]:
            logs = logs / f'restart_{generation[index]}'
        options = {}
        if self._lora_adapters:
            options['lora_adapters'] = self._lora_adapters
        if self._lora_directory is not None:
            options['lora'] = self._lora_directory
        if store is not None:
            from ember.weights.replica_gather import ReplicaGroup
            options['replica_group'] = ReplicaGroup(index, self.dp_size, str(Path(store.name) / 'weights'),
                                                     self._overlap)
        return DistributedEngine(config, devices=self.device_groups[index], **options,
                                 cpu_plan=self.cpu_plans[index], log_dir=logs, profile=profile,
                                 tokenizer_class_future=self._tokenizer_future)

    def _manifest(self):
        # The v1 disk field tp_size denotes group width, including pure EP.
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
        self._gather = self._select_gather(manifest)

    def _select_gather(self, manifest):
        mode = os.environ.get('EMBER_DP_WEIGHT_GATHER', 'auto')
        if mode not in ('0', '1', 'auto'):
            raise ValueError('EMBER_DP_WEIGHT_GATHER must be auto, 0 or 1')
        enabled, reason = self._plan_gather(manifest, mode)
        self._gather_reason = reason
        return enabled

    def _plan_gather(self, manifest, mode):
        if mode == '0':
            return False, 'disabled by EMBER_DP_WEIGHT_GATHER'
        library = os.environ.get('EMBER_WEIGHT_TRANSFER_LIBRARY')
        if mode == 'auto' and not library:
            return False, 'native transfer library unavailable'
        from ember.weights.replica_gather import supports_nvlink, splittable_index
        try:
            unit = self._validate_gather(manifest)
            # Old archives did not store the common stripe divisor.
            if unit is None:
                eligible = splittable_index(self.archive / 'dp_0/rank_0/weight-index.json', self.dp_size)
            else:
                eligible = unit > 0 and unit % self.dp_size == 0
            if not eligible:
                raise ValueError('DP weight AllGather requires equally splittable dense views')
        except ValueError as exc:
            if mode == '1':
                raise
            return False, str(exc)
        devices = [device for device, in self.device_groups]
        if mode == '1':
            return True, 'explicit identical replica stripes'
        if not supports_nvlink(devices, library):
            return False, 'incomplete NVLink connectivity or missing transfer symbols'
        return True, 'identical indexed replicas on NVLink'

    def _validate_gather(self, manifest):
        # A ReplicaGroup binds one worker per replica. Never exchange shards
        # across different TP ranks or mix expert and replicated parameters.
        if self.config.world_size != 1 or not self.config.decode_fastpath:
            raise ValueError('DP weight AllGather requires dense TP1 replicas')
        # The local descriptor exchange encodes peer IDs in one byte.
        if not 2 <= self.dp_size <= 256 or len(manifest['replicas']) != self.dp_size:
            raise ValueError('invalid single-node replica group')
        indices = set()
        for replica in manifest['replicas']:
            root = self.archive / replica['archive']
            record = json.loads((root / 'complete.json').read_text())
            group = record.get('execution_plan', {}).get('payload', {}).get('group', {})
            hashes = group.get('weight_indices', [])
            if (not group.get('startup', {}).get('weight_index') or len(hashes) != 1
                    or group['layout']['ffn'] != 'local'):
                raise ValueError('DP weight AllGather requires indexed dense SAVE archives')
            ranks = record.get('ranks')
            info = ranks[0]['stages']['weight_index'] if ranks else {}
            indices.add((hashes[0], info.get('stripe_unit')))
        if len(indices) != 1:
            raise ValueError('DP weight AllGather requires identical weight indices')
        return indices.pop()[1]

    def replace_adapter(self, alias, directory):
        if directory is None or not self._versions:
            raise ValueError('replacement requires a prepared adapter and a reserved spare graph slot')
        return self._versions.publish(alias,directory,replace=True)

    def collect_adapters(self):
        if self._versions:
            self._versions.collect()

    def load_adapter(self, alias, directory):
        """Install a prepared adapter in an unused graph slot on each replica."""
        if directory is None:
            raise ValueError('provide a prepared adapter directory')
        if not self._versions:
            raise ValueError('adapter changes require LoRA graph slots')
        return self._versions.publish(alias,directory)

    def unload_adapter(self, alias):
        """Retire an unused alias without disturbing unrelated requests."""
        if not self._versions:
            raise ValueError('adapter changes require LoRA graph slots')
        return self._versions.publish(alias,None)

    def _available(self):
        return range(self.dp_size)

    def _reserve(self,tokens=None,output=0,alias=None):
        with self._lock:
            if self._closing or self.state != 'ready':
                raise RuntimeError('DP engine is unavailable')
            available = self._available()
            if self._router and tokens is not None:
                index,charge = self._router.select(self,available,tokens,output,alias)
            else:
                index = min(available,key=lambda i:(self._pending[i],(i-self._next)%self.dp_size))
                charge = 0
            self._pending[index] += 1
            self._next = (index + 1) % self.dp_size
            return index,charge

    def _route_tokens(self,tokens,count,adapter,salt):
        if self._router and salt is not None:
            from ember.scheduling.scheduler import cache_tokens
            return self._reserve(cache_tokens(tuple(tokens),adapter,salt),count,None)
        return self._reserve(tokens,count,adapter)

    def _record_route(self,sink,index):
        if record:=getattr(sink,'http_record',None):
            generations=getattr(self,'_generations',None)
            record.replica=(index,generations[index] if generations else 0)

    def _choose(self):
        return self._reserve()[0]

    def _submit_one(self, method, prompt, max_new_tokens, sink, arrival_ns, timeout_ms, priority, adapter,cache_salt=None):
        if self._hybrid:
            options = dict(priority=priority,timeout_ms=timeout_ms)
            if cache_salt is not None:
                options['cache_salt']=cache_salt
            if adapter is not None:
                raise ValueError('hybrid tasks do not support adapters')
            return self.submit_generation(prompt,max_new_tokens,sink=sink,**options)
        if self._router and method=='submit_many':
            prompt = self.replicas[0].tokenizer.encode(prompt,add_special_tokens=True)
            method = 'submit_token_ids'
        index,charge = self._route_tokens(prompt,max_new_tokens,adapter,cache_salt)
        try:
            self._record_route(sink,index)
            options = {} if arrival_ns is None else {'arrival_ns': arrival_ns}
            if cache_salt is not None:
                options['cache_salt']=cache_salt
            if timeout_ms is not None:
                options['timeout_ms'] = timeout_ms
            if adapter is not None:
                options['adapter'] = adapter
            if priority != 0:
                options['priority'] = priority
            future = getattr(self.replicas[index], method)([prompt], max_new_tokens,
                                                            stream_sinks=[sink], **options)[0]
        except BaseException:
            self._complete(index,charge)
            raise
        future.add_done_callback(lambda _: self._complete(index,charge))
        return future

    def _complete(self, index,charge=0):
        with self._lock:
            self._pending[index] -= 1
            if charge:
                self._router.work[index] -= charge

    def submit_images(self, prompt, images, max_new_tokens=32, *, sink=None, timeout_ms=None, priority=0,cache_salt=None):
        index = self._choose()
        try:
            self._record_route(sink,index)
            future = self.replicas[index].submit_images(prompt, images, max_new_tokens, sink=sink, timeout_ms=timeout_ms, priority=priority,cache_salt=cache_salt)
        except BaseException:
            self._complete(index)
            raise
        future.add_done_callback(lambda _: self._complete(index))
        return future

    def submit_visual(self, visual, limit, sink=None, **options):
        index = self._choose()
        try:
            self._record_route(sink,index)
            future = self.replicas[index].submit_visual(visual,limit,sink,**options)
        except BaseException:
            self._complete(index)
            raise
        future.add_done_callback(lambda _:self._complete(index))
        return future

    def generate_images(self, prompt, images, max_new_tokens=32):
        return self.submit_images(prompt, images, max_new_tokens).result()

    def submit_many(self, prompts, max_new_tokens=32, **options):
        prompts = list(prompts)
        if any(not isinstance(prompt, str) or not prompt for prompt in prompts):
            raise ValueError('prompt must be a non-empty string')
        return self._submit_batch('submit_many', prompts, max_new_tokens, **options)

    def submit_token_ids(self, prompts, max_new_tokens=32, **options):
        return self._submit_batch('submit_token_ids', list(prompts), max_new_tokens, **options)

    def _submit_batch(self, method, prompts, count, *, stream_sinks=None, arrival_ns=None,
                      timeout_ms=None, priority=0, adapter=None,cache_salt=None):
        sinks = [None] * len(prompts) if stream_sinks is None else list(stream_sinks)
        levels = priority if isinstance(priority,(tuple,list)) else [priority]*len(prompts)
        aliases = adapter if isinstance(adapter,(tuple,list)) else [adapter]*len(prompts)
        if len(sinks)!=len(prompts) or len(levels)!=len(prompts) or len(aliases)!=len(prompts):
            raise ValueError('stream sink, priority or adapter count differs')
        futures = []
        try:
            for p, sink, level, alias in zip(prompts, sinks, levels, aliases):
                if alias is not None and self._versions:
                    futures.append(self._versions.submit(alias,lambda key:
                        self._submit_one(method,p,count,sink,arrival_ns,timeout_ms,level,key,cache_salt)))
                else:
                    futures.append(self._submit_one(method,p,count,sink,arrival_ns,timeout_ms,level,alias,cache_salt))
        except BaseException:
            for f in futures:
                f.abort()
            raise
        return futures

    def submit_generation(self, prompt, max_new_tokens=32, *, sink=None, **options):
        if options.get('adapter') is not None and self._versions:
            alias = options.pop('adapter')
            return self._versions.submit(alias,lambda key:
                self._dispatch_generation(prompt,max_new_tokens,sink,adapter=key,**options))
        return self._dispatch_generation(prompt,max_new_tokens,sink,**options)

    def _dispatch_generation(self, prompt, max_new_tokens, sink, **options):
        tokens = (self.replicas[0].tokenizer.encode(prompt,add_special_tokens=True)
                  if self._router and isinstance(prompt,str) else prompt)
        index,charge = self._route_tokens(tokens,max_new_tokens,options.get('adapter'),options.get('cache_salt'))
        try:
            self._record_route(sink,index)
            future = self.replicas[index].submit_generation(prompt,max_new_tokens,sink=sink,**options)
        except BaseException:
            self._complete(index,charge)
            raise
        future.add_done_callback(lambda _: self._complete(index,charge))
        return future

    def generate(self, prompt, max_new_tokens=32, **options):
        if options or self._hybrid:
            return self.submit_generation(prompt,max_new_tokens,**options).result()
        return self.submit_many([prompt], max_new_tokens)[0].result()

    def generate_many(self, prompts, max_new_tokens=32):
        return [future.result() for future in self.submit_many(prompts, max_new_tokens)]

    def generate_stream(self, prompt, max_new_tokens=32, *, prompt_token_ids=None, arrival_ns=None):
        sink = queue.SimpleQueue()
        if prompt_token_ids is None:
            future = self.submit_many([prompt], max_new_tokens, stream_sinks=[sink], arrival_ns=arrival_ns)[0]
        else:
            future = self.submit_token_ids([prompt_token_ids], max_new_tokens,
                                           stream_sinks=[sink], arrival_ns=arrival_ns)[0]
        return TokenStream(future, sink)

    def execution_stats(self):
        with self._lock:
            pending = list(self._pending)
        return {'state': self.state, 'dp_size': self.dp_size,
                'tp_size': self.layout.attention_tp, 'ep_size': self.layout.expert_parallel,
                'group_size': self.layout.width, 'attention_dp_size': self.layout.attention_dp,
                'device_groups': self.device_groups, 'pending': pending, 'weight_gather': self._gather,
                'weight_gather_reason': self._gather_reason,
                'routing': self._router.report() if self._router else None,
                'adapter_versions': self._versions.report() if self._versions else None,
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
