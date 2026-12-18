"""CPU coordinator with one independently bootstrapped process per GPU.

Only the coordinator schedules tokens. Every worker consumes the same ordered
StepPlan. Requests become visible only after a full-group readiness commit.
"""
from __future__ import annotations

from concurrent.futures import CancelledError, Future
from dataclasses import asdict
import importlib.util
from multiprocessing import Pipe
from multiprocessing.connection import wait
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from ember.scheduling.scheduler import Request, Scheduler, StepPlan, cache_tokens
from .layout import RequestSlots
from .topology import ParallelTopology
from ember.execution.planning import GroupPlan, agreed_attention
from .config import ParallelConfig, commit_archive, model_identity, validate_archive
from ember.scheduling.generation import StopTokens, TokenStream
from ember.models.adapter import validate_model_execution, dense_gqa, task_capability


def _model_identity(config):
    identity = {"configuration": config.compatibility(), "model": model_identity(config.model)}
    model = identity['model']
    override = getattr(config,'attention_windows',None)
    if override or model.get('use_sliding_window') or (
            model.get('layer_types') and set(model['layer_types'])!={'full_attention'}):
        from ember.cache.layer_attention import resolve_windows
        spans = resolve_windows(model,override or None)
        if spans:
            if not dense_gqa(config,model['model_type']) or config.decode_fusion or config.mixed_backbone:
                raise ValueError('window attention requires dense paged execution without fixed mixed buckets')
            model['ember_windows_v1'] = list(spans)
    if getattr(config,'reclaim_windows',False) and 'ember_windows_v1' not in model:
        raise ValueError('window reclamation needs a local attention layer')
    validate_model_execution(config, model)
    return identity


def _load_plan(config, identity):
    return GroupPlan.restore(config, identity, validate_archive(config.archive, identity))


class _WorkerGroup:
    """Lifecycle of a set of rank processes, independent of request scheduling."""

    def _spawn_workers(self, mode, width, timeout, *, module="ember.distributed.worker"):
        if os.name != "posix":
            raise RuntimeError("Distributed workers require Linux inherited control descriptors")
        rendezvous = "file://" + (Path(self._temporary.name) / "rendezvous").as_posix()
        env = os.environ.copy()
        env.update(EMBER_TP_PARENT=str(os.getpid()), PYTHONUNBUFFERED="1",
                   CUDA_VISIBLE_DEVICES=",".join(self.devices))
        env.setdefault("OMP_NUM_THREADS", "1")
        if mode in ("save", "load"):
            spec = importlib.util.find_spec("foundry")
            if spec is None or spec.origin is None:
                raise RuntimeError("Foundry is required for SAVE/LOAD")
            hook = Path(spec.origin).parent / "libcuda_hook.so"
            if not hook.is_file():
                raise RuntimeError("Foundry driver hook missing")
            env["LD_PRELOAD"] = str(hook) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
            env["FOUNDRY_MODE"] = mode
        else:
            if "foundry" in env.get("LD_PRELOAD", "").lower():
                raise ValueError("native/eager coordinator must run without a Foundry preload")
            env.pop("FOUNDRY_MODE", None)
        if mode=='load' and getattr(getattr(self,'group_plan',None),'images',()):
            from ember.execution.startup import inherit_image_startup
            inherit_image_startup(self.config,self.group_plan,env,self.replica_group)
        if module=='ember.distributed.worker' and mode == 'load' and env.get('EMBER_NATIVE_LOAD') == '1':
            if not env.get('EMBER_WEIGHT_TRANSFER_LIBRARY') or env.get('EMBER_EARLY_CUDA_INIT', '1') != '1':
                raise ValueError('native LOAD requires the transfer library and early CUDA')
            module = "ember.distributed.bootstrap"
        for rank in range(width):
            log = (self.log_dir / f"rank_{rank}.log").open("w", encoding="utf-8")
            self._logs.append(log)
            parent, child = Pipe(duplex=True)
            try:
                process = subprocess.Popen([sys.executable, "-m", module, "--rank", str(rank),
                                            "--control-fd", str(child.fileno())],
                                           env=env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True, pass_fds=(child.fileno(),))
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            self._processes.append(process)
            self._connections.append(parent)
        # Private inherited descriptors identify the children; no TCP listener,
        # authentication handshake or accept backlog participates in startup.
        hellos = self._receive_all(timeout)
        if any(hello.get("pid") != process.pid for hello, process in zip(hellos, self._processes)):
            raise RuntimeError("invalid worker identity")
        return rendezvous

    def _send_all(self, command):
        for connection in self._connections:
            connection.send(command)

    def _receive_all(self, timeout):
        deadline = time.monotonic() + timeout
        responses = {}
        pending = {connection: rank for rank, connection in enumerate(self._connections)}
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Distributed group timed out; logs: {self.log_dir}")
            ready = wait(pending, timeout=min(remaining, 0.1))
            for connection in ready:
                rank = pending.pop(connection)
                reply = connection.recv()
                if reply.get("error"):
                    raise RuntimeError(f"Distributed rank {rank} failed:\n{reply['error']}")
                responses[rank] = reply
            if not ready:
                for rank in pending.values():
                    if self._processes[rank].poll() is not None:
                        raise RuntimeError(f"Distributed rank {rank} exited; see {self.log_dir / f'rank_{rank}.log'}")
        return [responses[r] for r in range(len(self._connections))]

    def _stop_workers(self):
        for process in self._processes:
            if process.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()
                except ProcessLookupError:
                    pass
        for process in self._processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait(timeout=5)
        for connection in self._connections:
            connection.close()
        for log in self._logs:
            log.close()


class GenerationFuture(Future):
    """cancel() keeps standard Future semantics. abort() also stops active work."""
    def __init__(self, inbox, request_id, deadline=None):
        super().__init__()
        self.request_id, self.deadline = request_id, deadline
        self._inbox = inbox

    def abort(self):
        if self.cancel():
            return
        with self._condition:
            if self._inbox is not None and not self.done():
                self._inbox.put(dict(op='abort', future=self))
                self._inbox = None


def _deadline(timeout_ms, arrival_ns):
    if timeout_ms is None:
        return None
    if type(timeout_ms) is not int or timeout_ms <= 0:
        raise ValueError('timeout_ms must be a positive integer')
    return arrival_ns + timeout_ms * 1_000_000


class DistributedEngine(_WorkerGroup):
    replica_group = None
    _resident = parked = None
    _park_on_close = False
    _lora = None
    _adapters = None
    _adapter_slots = None
    _score_graph = False
    _staged_adapter = None
    _sampling = None
    _speculating = 0
    _greedy_tail = None
    _tail_steps = _tail_bonus = 0
    _deadlines = None
    _admission = None
    _vision = None
    _host_cache = None
    _image_slots = None
    _encoder = None

    def __init__(self, config: ParallelConfig, *, tokenizer=None, log_dir=None, profile=False,
                 devices=None, cpu_plan=None, tokenizer_class_future=None, replica_group=None, _resident=None, lora=None,
                 lora_adapters=None):
        self._resident = _resident
        self._park_on_close = _resident is not None
        self.replica_group = replica_group
        self.config = config
        self.profile = profile
        self.devices = tuple(devices) if devices is not None else None
        self._processes = []
        self._connections = []
        self._logs = []
        self._failure = None
        self._closing = False
        self._lock = threading.Lock()
        self._queue = queue.Queue()
        if config.max_inflight_requests or config.max_inflight_tokens:
            from ember.scheduling.admission import Admission
            self._admission = Admission(config.max_inflight_requests,config.max_inflight_tokens)
        self._futures = {}
        self._sinks = {}
        self._requests = {}
        self._planned = {}
        self._score_graph = bool(config.score_graph)
        self._chunk_steps = 0
        self._kv_residency = None
        self._pending_decode = None
        self._decode_ticket = 0
        self.memory_budget = None
        self.completed_metrics = []
        self.state = "preparing"
        self._temporary = tempfile.TemporaryDirectory(prefix="ember-distributed-")
        self.log_dir = Path(log_dir or tempfile.mkdtemp(prefix="ember-distributed-logs-"))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        try:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            self.devices, = ParallelTopology.from_config(config).device_groups(visible, self.devices)
            self.worker_cpu_plan = {'rank_cpus':[None]*config.world_size,'bound':False}
            # Only commit_ready consumes the CPU choices. Keep the topology
            # query out of the dependency chain leading to the first DMA.
            late_affinity = (config.mode == 'load' and config.worker_cpu_affinity and cpu_plan is None
                             and os.environ.get('EMBER_NATIVE_LOAD') == '1')
            if config.worker_cpu_affinity and not late_affinity:
                if cpu_plan is None:
                    from .worker_affinity import plan_worker_cpus
                    cpu_plan = plan_worker_cpus(self.devices)
                self.worker_cpu_plan = cpu_plan
            self.identity = _model_identity(config)
            self._vision = self.identity['model'].get('ember_vision')
            if lora_adapters or config.lora_graph:
                quant = self.identity['model'].get('quantization_config')
                if lora is not None or config.ep_attention_dp or self._vision or (quant and quant['format']!='int8'):
                    raise ValueError('adapter batches require an unmerged floating or INT8 text model with shared attention')
            if lora_adapters:
                if not isinstance(lora_adapters,dict) or any(not isinstance(k,str) or not k for k in lora_adapters):
                    raise ValueError('expected nonempty LoRA names mapped to prepared directories')
                from ember.weights.lora import open_plan
                self._adapters = {k:open_plan(config.model,path) for k,path in lora_adapters.items()}
            if config.lora_graph:
                from ember.weights.graph_lora import validate_layout
                validate_layout(config.lora_graph,self._adapters)
                self._adapter_slots = {alias:i for i,alias in enumerate(self._adapters or (),1)}
            if lora is not None:
                from ember.weights.lora import open_plan
                if self.identity['model'].get('quantization_config'):
                    raise ValueError('quantized LoRA requires named request adapters')
                self._lora = open_plan(config.model, lora)
            self.saved_attention = None
            if config.mode == "load":
                self.group_plan, self.saved_attention = _load_plan(config, self.identity)
            else:
                model = self.identity['model']
                self.group_plan = GroupPlan.resolve(config, model['model_type'], model=model)
                if config.mode == "save":
                    Path(config.archive).mkdir(parents=True, exist_ok=False)
            self.layout = self.group_plan.layout
            self.startup_stages = {}
            def prepare_tokenizer():
                nonlocal tokenizer
                stage = time.perf_counter()
                self.startup_stages['tokenizer_started_seconds'] = stage - started
                if tokenizer is None:
                    if tokenizer_class_future is None:
                        from ember.execution.startup import startup_overlap, tokenizer_class
                        AutoTokenizer = tokenizer_class(config.model if startup_overlap(config) else None)
                    else:
                        AutoTokenizer = tokenizer_class_future.result()
                    self.startup_stages['tokenizer_class'] = AutoTokenizer.__name__
                    tokenizer = AutoTokenizer.from_pretrained(config.model, local_files_only=True,
                                                              trust_remote_code=False)
                self.tokenizer = tokenizer
                self.stop_tokens = StopTokens(config.model, tokenizer.eos_token_id)
                self.startup_stages['tokenizer_seconds'] = time.perf_counter() - stage

            tokenizer_overlap = os.environ.get('EMBER_TOKENIZER_OVERLAP') == '1'
            if not tokenizer_overlap:
                prepare_tokenizer()
            if os.environ.get('EMBER_IMPORT_AUDIT') == '1':
                from ember.execution.startup import import_snapshot
                self.startup_stages['imports'] = dict(dispatch=import_snapshot())
            self._start_workers()
            self.startup_stages['workers_dispatched_seconds'] = time.perf_counter() - started
            if tokenizer_overlap:
                prepare_tokenizer()
            if late_affinity:
                from .worker_affinity import host_topology, placement
                begin = time.perf_counter()
                key = (self.devices, os.sched_getaffinity(0))
                cached = getattr(_resident, '_affinity', None)
                if cached is not None and cached[0] == key:
                    topology = None
                    self.worker_cpu_plan = cached[1]
                    self.startup_stages['affinity_cached'] = True
                else:
                    topology = host_topology()
                self.startup_stages['affinity_after_dispatch'] = time.perf_counter() - begin
            self.rank_startup = self._receive_all(config.timeout)
            if self._adapters:
                expected = {k:v['digest'] for k,v in self._adapters.items()}
                if any(r['stages']['adapters']['digests']!=expected for r in self.rank_startup):
                    raise RuntimeError('adapter bank differs between ranks')
            if self._lora is not None:
                self._confirm_lora(self._lora, [r['stages']['lora'] for r in self.rank_startup])
            if late_affinity and topology is not None:
                self.worker_cpu_plan = placement([r['gpu_node'] for r in self.rank_startup], topology)
                if _resident is not None:
                    _resident._affinity = key, self.worker_cpu_plan
            self.startup_stages['receipts_seconds'] = time.perf_counter() - started
            self.startup_stages['coordinator_torch_loaded'] = 'torch' in sys.modules
            if any(reply.get("state") != "graphs_ready" for reply in self.rank_startup):
                raise RuntimeError("rank did not finish graph preparation")
            self.attention_profile = agreed_attention(self.rank_startup)
            from ember.cache.capacity_plan import agreed_kv_capacity
            self.num_blocks = agreed_kv_capacity(self.rank_startup)
            self._slots = (RequestSlots(self.layout, self.num_blocks, config.block_size, config.decode_plan)
                           if self.layout.private_rows else None)
            scheduler = Scheduler
            if config.reclaim_windows:
                from ember.cache.window_schedule import WindowScheduler
                scheduler = WindowScheduler
            self.scheduler = scheduler(max_batch=config.max_batch, max_context=config.max_context,
                                       block_size=config.block_size,
                                       num_blocks=self.num_blocks - self.layout.private_rows,
                                       shared_decode_kv=self._slots is None,
                                       paged_context=config.attention == 'flashinfer' and not config.decode_fusion)
            schedule = config.schedule
            self.scheduler.configure_prefill_deadline(schedule.streaming_ttft_ms, schedule.streaming_step_ms,
                                                      schedule.recover_backlog)
            if schedule.graph_policy:
                routes = ()
                if config.graph_schedule:
                    ranks = record['ranks'] if config.mode == 'load' else self.rank_startup
                    routes = ranks[0]['stages']['mixed_row_routes']
                self.scheduler.configure_graph_schedule(schedule.graph_policy, routes)
                self.scheduler.prefix.leaf_candidates = schedule.kv_leaf_candidates
            if config.elastic_kv:
                from ember.cache.kv_residency import KVResidencyTracker
                plans = [r['kv_residency'] for r in self.rank_startup]
                if any(p != plans[0] for p in plans[1:]):
                    raise ValueError('rank KV residency plans differ')
                pinned = config.load_kv_groups if config.memory_isolation == 'kv' else 1
                if config.reclaim_windows:
                    from ember.cache.window_plan import WindowTracker
                    self._kv_residency = WindowTracker(self.scheduler,plans[0])
                else:
                    self._kv_residency = KVResidencyTracker(plans[0]['blocks_per_group'], pinned=pinned)
                if config.device_memory_budget_mib:
                    from ember.cache.capacity_plan import physical_kv_budget,capped_kv_budget
                    self.memory_budget = physical_kv_budget(plans,
                        [r['budget_snapshot'] for r in self.rank_startup],
                        (config.load_device_memory_budget_mib or config.device_memory_budget_mib)*1024**2,
                        fixed_groups=config.load_kv_groups)
                    if config.kv_budget_mib:
                        self.memory_budget = capped_kv_budget(self.memory_budget,config.kv_budget_mib)
                    self._kv_ceiling = self.memory_budget
                    self.scheduler.configure_budget(self._kv_residency,self.memory_budget['kv_group_limit'],
                                                    lifetime=config.lifetime_admission)
                    if config.guard_decode_cost:
                        from ember.scheduling.lifetime import decode_boundaries
                        self.scheduler.decode_boundaries = decode_boundaries(
                            config.decode_plan.lookup,[r['stages']['live_kv_slots'] for r in self.rank_startup])
                else:
                    self.scheduler.blocks.configure_residency(self._kv_residency)
            # Graphs may restore incrementally, but publish executable buckets
            # only after weights, runtime state and prefill are ready on all ranks.
            self.bucket_ready_ranks = {}
            if config.uses_init_plan:
                for reply in self.rank_startup:
                    if reply['graph_materialize'].get('execution_binding_source') == 'resident':
                        buckets = reply['stages']['decode_buckets']
                    else:
                        buckets = reply['graph_materialize'].get('bucket_restored_seconds', {})
                    for bucket in buckets:
                        self.bucket_ready_ranks.setdefault(int(bucket), []).append(reply['rank'])
            if config.mode == "save":
                commit_archive(config.archive, self.identity, self.rank_startup,
                               self.group_plan.archive(self.identity, self.attention_profile, self.rank_startup))
            for connection,cpu in zip(self._connections,self.worker_cpu_plan['rank_cpus']):
                connection.send({"op":"commit_ready","host_cpu":cpu})
            ready = self._receive_all(config.timeout)
            if any(r.get("state") != "ready" for r in ready):
                raise RuntimeError("full-group readiness commit failed")
            for record,reply in zip(self.rank_startup,ready):
                record['host_cpu'] = reply['host_cpu']
            if 'imports' in self.startup_stages:
                self.startup_stages['imports']['ready'] = import_snapshot()
            self.state = "ready"
            self.startup_seconds = time.perf_counter() - started
            self._thread = threading.Thread(target=self._work, name="ember-distributed-scheduler", daemon=True)
            self._thread.start()
        except BaseException:
            self.state = "failed"
            self._stop_workers()
            self._temporary.cleanup()
            raise

    def _start_workers(self):
        if self._resident is None:
            rendezvous = self._spawn_workers(self.config.mode, self.config.world_size, self.config.timeout)
        else:
            rendezvous = self._resident._acquire(self)
        request = dict(config=asdict(self.config), identity=self.identity, rendezvous=rendezvous,
                       group_plan=self.group_plan, saved_attention=self.saved_attention,
                       replica_group=self.replica_group)
        if self._lora is not None:
            request['lora'] = self._lora
        if self._adapters:
            request['adapters'] = self._adapters
        self._send_all(request)

    def _rpc(self, op, **kwargs):
        # One outstanding RPC. An accepted prefill may still submit/run kernels;
        # each worker fences it before acting on the next ordered command.
        # Lookup only sends its payload to the proposer. Leave target mapping
        # changes for the next all-rank command that actually accesses KV.
        if self._kv_residency is not None and op!='draft_lookup' and 'kv_residency' not in kwargs:
            enters_decode = (op == 'prefill_batch' and any(c.sample for c in kwargs['chunks'])) or (
                op == 'execute' and any(t.sample and t.position + 1 ==
                    len(self.scheduler.get(t.request_id).prompt_tokens) for t in kwargs['plan'].tasks))
            if enters_decode or op == 'sample_batch':
                self._kv_residency.reserve(self.scheduler.decode_lookahead_groups())
            elif not self.scheduler.has_work:
                self._kv_residency.reserve(())
            delta = self._kv_residency.take()
            if delta is not None:
                kwargs['kv_residency'] = delta
        if op == 'prefill_batch' and kwargs.get('ep_local'):
            chunks, tables = kwargs.pop('chunks'), kwargs.pop('block_tables')
            for connection, part in zip(self._connections, self._slots.parts):
                connection.send(dict(op=op, chunks=chunks[part], block_tables=tables[part], **kwargs))
        elif op=='draft_lookup':
            self._connections[0].send(dict(op=op,**kwargs))
            for conn in self._connections[1:]:
                conn.send(dict(op=op))
        elif op=='sample_batch' and kwargs.get('draws'):
            # Only the selecting rank consumes RNG, masks and sparse biases.
            self._connections[0].send(dict(op=op,**kwargs))
            kwargs['draws'] = [(i,None) for i,_ in kwargs['draws']]
            for conn in self._connections[1:]:
                conn.send(dict(op=op,**kwargs))
        elif op == 'execute' and self._slots is not None:
            plans = self._slots.split_decode(kwargs.pop('plan'))
            for connection, local in zip(self._connections, plans):
                connection.send({'op': op, **kwargs, 'plan': local})
        else:
            self._send_all({"op": op, **kwargs})
        replies = self._receive_all(self.config.timeout)
        if self._pending_decode is not None:
            pending, self._pending_decode = self._pending_decode, None
            tokens = ({key: token for reply in replies for key, token in reply['completed'].items()}
                      if self.config.schedule.owner_relay else replies[0]['completed'])
            sampled, completed = self.scheduler.resolve_decode(pending, tokens)
            self._publish(sampled, completed)
        return replies

    def _enqueue_requests(self, items):
        with self._lock:
            if self._closing or self._failure or self.state != "ready":
                raise RuntimeError("Distributed engine is unavailable") from self._failure
            if self._admission:
                self._admission.reserve(items)
            self._queue.put(items)

    def submit_many(self, prompts, max_new_tokens=32, *, stream_sinks=None, arrival_ns=None,
                    timeout_ms=None, priority=0, adapter=None, cache_salt=None):
        if arrival_ns is None:
            arrival_ns = time.perf_counter_ns()
        tokenized = []
        for prompt in prompts:
            if not isinstance(prompt, str) or not prompt:
                raise ValueError("prompt must be a non-empty string")
            tokenized.append(self.tokenizer.encode(prompt, add_special_tokens=True))
        return self.submit_token_ids(tokenized, max_new_tokens, stream_sinks=stream_sinks,
                                     arrival_ns=arrival_ns, timeout_ms=timeout_ms, priority=priority, adapter=adapter,cache_salt=cache_salt)

    def submit_token_ids(self, prompts, max_new_tokens=32, *, stream_sinks=None, arrival_ns=None,
                         timeout_ms=None, priority=0, adapter=None, cache_salt=None):
        """Accept already-tokenized prompts through the same request/EOS queue."""
        if arrival_ns is None:
            arrival_ns = time.perf_counter_ns()
        deadline = _deadline(timeout_ms, arrival_ns)
        items = []
        if stream_sinks is None:
            stream_sinks = [None] * len(prompts)
        if len(prompts) != len(stream_sinks):
            raise ValueError("stream sink count differs")
        priorities = priority if isinstance(priority, (tuple,list)) else [priority] * len(prompts)
        aliases = adapter if isinstance(adapter,(tuple,list)) else [adapter]*len(prompts)
        for prompt, sink, level, alias in zip(prompts, stream_sinks, priorities, aliases, strict=True):
            if alias is not None:
                self._check_adapter(alias)
            if self._vision and any(t < 0 or t >= self.identity['model']['vocab_size'] for t in prompt):
                raise ValueError('visual token rows are reserved for image requests')
            request = Request(uuid.uuid4().hex, tuple(prompt), max_new_tokens,
                              eos_token_id=self.stop_tokens.resolve(self.tokenizer.eos_token_id),
                              arrival_ns=arrival_ns, priority=level, adapter=alias,cache_salt=cache_salt)
            if alias is not None:
                request.sampler = None  # Select the adapter-aware batch path, with greedy candidates.
            future = GenerationFuture(self._queue, request.request_id, deadline)
            items.append((request, future, sink, time.perf_counter() if self.profile else 0.0))
        self._enqueue_requests(items)
        return [item[1] for item in items]

    def submit_images(self, prompt, images, max_new_tokens=32, *, sink=None, timeout_ms=None, priority=0, cache_salt=None):
        """Install image features and admit their request as one ordered operation."""
        if not self._vision:
            raise ValueError('this deployment has no image encoder')
        from ember.vision import ImageSession, ImageSlots, expand
        arrival = time.perf_counter_ns()
        images = list(images)
        with self._lock:
            if self._closing or self._failure:
                raise RuntimeError('engine unavailable')
            if self._image_slots is None:
                self._image_slots = ImageSlots(self._vision['max_images'])
        future = GenerationFuture(self._queue, uuid.uuid4().hex, _deadline(timeout_ms, arrival))
        first = self._image_slots.reserve(len(images), future)
        try:
            tokens = expand(self.tokenizer, prompt, len(images),
                            self.identity['model']['vocab_size'], self._vision, first=first)
            request = Request(future.request_id, tuple(tokens), max_new_tokens,
                              eos_token_id=self.stop_tokens.resolve(self.tokenizer.eos_token_id),
                              arrival_ns=arrival, priority=priority,cache_salt=cache_salt)
            if self._admission:
                self._admission.reserve([(request,future)])
            if request.capacity_tokens > self.config.max_context:
                raise ValueError('expanded image prompt exceeds context')
            with self._lock:
                if self._closing or self._failure:
                    raise RuntimeError('engine unavailable')
                if self._encoder is None:
                    self._encoder = ImageSession(self.config.model, self._vision)
                encoder = self._encoder
            features = encoder.encode(images)
            rows = len(images) * self._vision['patches']
            if len(features) != rows * self._vision['width'] * 4:
                raise ValueError('unexpected image feature shape')
            with self._lock:
                if self._closing or self._failure:
                    raise RuntimeError('engine unavailable')
                args = dict(features=features, offset=first * self._vision['patches'])
                self._queue.put(dict(op='stage_image', arguments=args, request=request,
                                     sink=sink, future=future, rows=rows))
        except BaseException:
            future.cancel()  # No request can own the rows on failed submission.
            raise
        return future

    def generate_images(self, prompt, images, max_new_tokens=32):
        return self.submit_images(prompt, images, max_new_tokens).result()

    def load_adapter(self, alias, directory):
        """Install a prepared adapter in an unused graph slot on each replica."""
        if directory is None:
            raise ValueError('provide a prepared adapter directory')
        from ember.weights.adapter_control import change
        return change((self,),alias,directory)[0]

    def unload_adapter(self, alias):
        """Retire an unused alias without disturbing unrelated requests."""
        from ember.weights.adapter_control import change
        return change((self,),alias,None)[0]

    def _check_adapter(self, alias):
        pending = self._staged_adapter
        if pending and alias==pending[0]:
            raise ValueError('LoRA adapter is being updated')
        if not isinstance(alias,str) or not self._adapters or alias not in self._adapters:
            raise ValueError('unknown LoRA adapter')

    def submit_generation(self, prompt, max_new_tokens=32, *, sink=None, timeout_ms=None,
                          priority=0, adapter=None, cache_salt=None, **options):
        if adapter is not None:
            self._check_adapter(adapter)
            if 'speculative_tokens' in options or 'draft_model' in options:
                raise ValueError('speculation requires the base model')
        if not options:
            method = self.submit_many if isinstance(prompt,str) else self.submit_token_ids
            return method([prompt],max_new_tokens,stream_sinks=[sink],timeout_ms=timeout_ms,priority=priority,adapter=adapter,cache_salt=cache_salt)[0]
        deadline = _deadline(timeout_ms, time.perf_counter_ns())
        from ember.scheduling.sampling import submit
        future = GenerationFuture(self._queue, uuid.uuid4().hex, deadline)
        return submit(self,prompt,max_new_tokens,options,future,sink,priority,adapter,cache_salt)

    def generate(self, prompt, max_new_tokens=32, **options):
        return self.submit_generation(prompt,max_new_tokens,**options).result()

    def generate_many(self, prompts, max_new_tokens=32):
        return [future.result() for future in self.submit_many(prompts, max_new_tokens)]

    def generate_stream(self, prompt, max_new_tokens=32, *, prompt_token_ids=None, arrival_ns=None):
        sink = queue.SimpleQueue()
        if prompt_token_ids is None:
            future = self.submit_many([prompt], max_new_tokens, stream_sinks=[sink], arrival_ns=arrival_ns)[0]
        else:
            future = self.submit_token_ids([prompt_token_ids], max_new_tokens, stream_sinks=[sink],
                                           arrival_ns=arrival_ns)[0]
        return TokenStream(future, sink)

    def _admit(self, items):
        if isinstance(items, dict):
            future = items["future"]
            if items.get('op') == 'abort':
                self._abort((future.request_id,))
                return
            if not future.set_running_or_notify_cancel():
                return
            if items.get('op') == 'stage_image' and future.deadline and time.perf_counter_ns() >= future.deadline:
                future.set_exception(TimeoutError('generation deadline exceeded'))
                return
            # Rebinding leased rows only invalidates cached prefixes. Live requests
            # hold their own KV references and use disjoint visual rows.
            if items.get('op') in ('stage_adapter','finish_adapter'):
                from ember.weights.adapter_control import stage, finish
                action = stage if items['op']=='stage_adapter' else finish
                try:
                    future.set_result(action(self,**items['arguments']))
                except BaseException as exc:
                    future.set_exception(exc)
                    raise
                return
            if items.get('op')=='set_lora' and self._host_cache:
                future.set_exception(ValueError('disable host KV caching before changing merged adapters'))
                return
            if items.get('op')=='set_lora' and (self._adapters or self._staged_adapter):
                future.set_exception(ValueError('per-request adapters are active'))
                return
            if items.get('op')=='kv_ship':
                from ember.cache.transfer import ship
                try:
                    future.set_result(ship(self,**items['arguments']))
                except BaseException as exc:
                    future.set_exception(exc)
                    raise
                return
            if items.get('op')=='kv_external':
                from ember.cache.transfer import install,locate
                args = items['arguments']
                store = args['source']
                ticket = args['ticket']
                if (not self._host_cache or store is not self._host_cache.external or
                        self._lora or locate(self.scheduler,ticket.tokens)):
                    future.set_result(0)
                else:
                    try:
                        future.set_result(install(self,ticket) or 0)
                    except Exception as exc:
                        future.set_exception(exc)
                        raise
                return
            if items.get('op')=='kv_prefetch':
                if not self._host_cache:
                    future.set_exception(RuntimeError('host prefix cache is disabled'))
                    return
                try:
                    tokens=items['arguments']['tokens']
                    count=self._host_cache.restore(tokens)
                    if not count and self._host_cache.external:
                        from ember.cache.transfer import locate
                        page=self._host_cache.layout.page
                        aligned=len(tokens)//page*page
                        if not aligned or locate(self.scheduler,tokens[:aligned]):
                            future.set_result(0)
                        else:
                            self._host_cache.external.prefetch(tokens,future,**items['arguments'].get('cost',{}))
                    else:
                        future.set_result(count)
                except BaseException as exc:
                    future.set_exception(exc)
                    raise
                return
            if self.scheduler.has_work and items.get('op') != 'stage_image':
                future.set_exception(RuntimeError("diagnostic requires an idle engine"))
                return
            try:
                if items.get('op')=='kv_host':
                    if self._host_cache:
                        self._host_cache.advance(flush=True)
                        self._host_cache.close()
                    self._host_cache = items['arguments']['cache']
                    future.set_result(None)
                    return
                if items.get('op') in ('kv_export','kv_install'):
                    from ember.cache.transfer import control
                    future.set_result(control(self,items['op'],items['arguments']))
                    return
                if items.get('op') == 'kv_resize':
                    budget = items['arguments']['budget']
                    self.scheduler.resize_kv(budget['kv_group_limit'])
                    # The ordered RPC applies pending unmaps and fences every
                    # rank before acknowledging the new admission limit.
                    reports = self._rpc('kv_memory')
                    self.memory_budget = budget
                    future.set_result(reports)
                    return
                if items.get('op') == 'kv_reclaim':
                    target = items['arguments']['target_mib']*1024**2
                    group_bytes = self.rank_startup[0]['kv_residency']['group_bytes']
                    self.scheduler.prefix.reclaim_to_groups(target//group_bytes)
                    future.set_result(self._rpc('kv_memory'))
                    return
                if items.get('op') not in ('kv_memory','kv_release'):
                    self.scheduler.prefix.clear()  # Diagnostics overwrite physical KV.
                result = self._rpc(items.get("op", "validate"), **items.get("arguments", {}))
                if items.get('op') == 'set_lora':
                    self._confirm_lora(items['arguments']['adapter'], result)
                if items.get('op') == 'stage_image':
                    if any(r['rows'] != items['rows'] for r in result):
                        raise RuntimeError('inconsistent image bindings across ranks')
                    request = items['request']
                    self._register(request, future, items['sink'], request.arrival_ns / 1e9)
                    return
                future.set_result(result)
            except BaseException as exc:
                future.set_exception(exc)
                raise
            return
        for request, future, sink, submitted in items:
            if not future.set_running_or_notify_cancel():
                continue
            self._register(request, future, sink, submitted)

    def _register(self, request, future, sink, submitted):
        try:
            deadline = getattr(future, 'deadline', None)
            if deadline and time.perf_counter_ns() >= deadline:
                raise TimeoutError('generation deadline exceeded')
            if request.adapter is not None:
                # A queued unload may have overtaken caller-side tokenization.
                self._check_adapter(request.adapter)
            elif self._host_cache:
                self._host_cache.admit(request)
            if sink is not None and hasattr(sink,'admitted'):
                request.watch(sink)
            self.scheduler.submit(request)
            if deadline:
                if not self._deadlines:
                    self._deadlines = {}
                    self._next_expiry = deadline
                self._deadlines[request.request_id] = deadline
                self._next_expiry = min(self._next_expiry, deadline)
            if hasattr(request,'sampler'):
                if self._sampling is None:
                    self._sampling = {}
                self._sampling[request.request_id] = request.sampler
                if request.sampler.speculation:
                    self._speculating += 1
            self._futures[request.request_id] = future
            if self.profile:
                self._requests[request.request_id] = (submitted, [])
            if sink is not None:
                self._sinks[request.request_id] = sink
        except Exception as exc:
            future.set_exception(exc)

    def _detach(self, key):
        if self._greedy_tail:
            self._greedy_tail.pop(key,None)
        if self._slots is not None:
            self._slots.owners.pop(key, None)
        self._sinks.pop(key, None)
        if self._deadlines:
            self._deadlines.pop(key, None)
        sampler = self._sampling and self._sampling.pop(key, None)
        if sampler and sampler.speculation:
            self._speculating -= 1
        return self._futures.pop(key), sampler

    def _abort(self, keys, *, expired=False):
        if any(self.scheduler.is_active(key) for key in keys):
            # One ordered fence covers all accepted work, including shared relay slots.
            self._rpc('flush')
        for key in keys:
            if key not in self._futures:  # final token won the race
                continue
            self.scheduler.abort(key)
            if self._kv_residency is not None and not self.scheduler.has_work:
                self._sync_residency()
            future, _ = self._detach(key)
            if self.profile:
                self._requests.pop(key)
            future.set_exception(TimeoutError('generation deadline exceeded') if expired
                                 else CancelledError('request aborted'))

    def _expire(self):
        now = time.perf_counter_ns()
        if now < self._next_expiry:
            return
        self._abort([k for k, end in self._deadlines.items() if end <= now], expired=True)
        if self._deadlines:
            self._next_expiry = min(self._deadlines.values())

    def _admit_idle(self, items):
        """Bound only the idle-to-prefill transition; active decode never waits."""
        if isinstance(items, dict) or not self.config.admission_window_ms:
            self._admit(items)
            return False
        started = time.monotonic()
        deadline = started + self.config.admission_window_ms / 1000
        target = min(self.config.max_batch, self.config.coalesce_requests) if self.config.coalesce_prefill else self.config.max_batch
        count = len(items)
        self._admit(items)
        draining = False
        extended = False
        while count < target:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # A split local EP batch can duplicate a long prefill on all ranks.
                # Reuse the bounded extension for an arriving burst, never a lone request.
                if (not extended and target >= 8 and
                        (count >= target // 2 or (count >= 2 and self.config.coalesce_prefill
                                                 and self.config.schedule.local_prefill))):
                    deadline = started + 2 * self.config.admission_window_ms / 1000
                    extended = True
                    continue
                break
            if self._deadlines:
                remaining = min(remaining * 1e9, self._next_expiry - time.perf_counter_ns()) / 1e9
                if remaining <= 0:
                    break
            try:
                items = self._queue.get(timeout=remaining)
            except queue.Empty:
                continue
            if items is None:
                draining = True
                break
            self._admit(items)
            if isinstance(items, dict):
                break
            count += len(items)
        stats = getattr(self, '_admission_stats', None)
        if stats is None:
            stats = self._admission_stats = dict(idle_batches=0, queued_requests=0, max_batch=0, window_seconds=0.0)
        stats['idle_batches'] += 1
        stats['queued_requests'] += count
        stats['max_batch'] = max(stats['max_batch'], count)
        stats['window_seconds'] += time.monotonic() - started
        return draining

    def _work(self):
        policy = self.config.schedule
        iteration_options = policy.iteration_options(self.scheduler.max_batch)
        draining = False
        if self.profile:
            from ember.scheduling.scheduling_profile import SchedulingProfile
            self._scheduling_profile = SchedulingProfile(self.config)
        try:
            while True:
                if not self.scheduler.has_work and self._pending_decode is not None:
                    self._rpc('flush')
                if self._host_cache:
                    self._host_cache.advance(flush=not self.scheduler.has_work)
                if not self.scheduler.has_work:
                    if draining:
                        break
                    try:
                        items = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        if any(process.poll() is not None for process in self._processes):
                            raise RuntimeError("Distributed worker exited while the engine was idle")
                        continue
                    if items is None:
                        break
                    draining = self._admit_idle(items)
                while True:
                    try:
                        items = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if items is None:
                        draining = True
                        break
                    self._admit(items)
                if self._deadlines:
                    self._expire()
                if not self.scheduler.has_work:
                    continue
                deferred_work = False
                executed = False
                if self._sampling:
                    from ember.scheduling.sampling import step
                    step(self,iteration_options)
                    deferred_work = self._pending_decode is not None
                    executed = True
                elif policy.chunk_size:
                    if self.profile:
                        plan_started = time.perf_counter_ns()
                    iteration = self.scheduler.plan_iteration(**iteration_options)
                    if self.profile:
                        self._scheduling_profile.record(iteration, time.perf_counter_ns() - plan_started)
                    joint = (policy.overlap and iteration.decode.tasks and iteration.prefills
                             and all(t.sample for t in iteration.decode.tasks))
                    mixed = joint and policy.mixed_forward
                    ep_mixed = (policy.mixed_forward and self._slots is not None and iteration.prefills
                                and self._slots.can_mix(iteration.decode, self._pending_decode))
                    if iteration.decode.tasks and not (joint or ep_mixed):
                        decode = StepPlan(iteration.decode.tasks, iteration.copies)
                        if self._greedy_tail and not iteration.prefills and self._pending_decode is None:
                            from ember.scheduling.speculation import finish_mixed
                            if not finish_mixed(self,decode):
                                deferred_work = self._execute_step(decode)
                        else:
                            deferred_work = self._execute_step(decode)
                        executed = True
                    if iteration.prefills:
                        chunks = iteration.prefills
                        copies = iteration.copies if joint or ep_mixed or not iteration.decode.tasks else ()
                        arguments = {}
                        sample_relay = policy.prefill_relay and any(c.sample for c in chunks)
                        if joint or sample_relay:
                            ticket = self._decode_ticket
                            self._decode_ticket += 1
                        if joint:
                            arguments = {'mixed_decode' if mixed else 'decode_plan': iteration.decode, 'ticket': ticket}
                        if sample_relay or mixed:
                            arguments['prefill_ticket'] = ticket
                        dispatch_chunks = chunks
                        if ep_mixed:
                            arguments['mixed_decode'] = iteration.decode
                        if mixed or ep_mixed:
                            from ember.execution.mixed_forward import mixed_chunks
                            dispatch_chunks = mixed_chunks(iteration.decode, chunks)
                        ep_local = (policy.local_prefill and not iteration.decode.tasks
                                    and self._slots.assign_prefill(chunks, self._pending_decode))
                        if ep_local:
                            arguments['ep_local'] = True
                        replies = self._rpc("prefill_batch", chunks=dispatch_chunks, copies=copies,
                            block_tables=tuple(self.scheduler.get(c.request_id).blocks for c in dispatch_chunks), **arguments)
                        if joint:
                            self._pending_decode = self.scheduler.submit_decode(iteration.decode, ticket)
                            size = len(iteration.decode.tasks)
                            self._planned[size] = self._planned.get(size, 0) + 1
                        deferred_work = replies[0].get('queued', False)
                        executed = True
                        # For non-sampling prefill, the receipt may only promise
                        # ordered execution. Logical progress/prefixes can feed
                        # the next plan: physical reuse and reads are fenced by
                        # every worker before that plan executes. No user result
                        # is published until a sampling command really completes.
                        self.scheduler.complete_copies(copies)
                        samples = ({k: v for reply in replies for k, v in reply['samples'].items()}
                                   if ep_local else replies[0]['samples'])
                        if ep_mixed:
                            self._complete_step(iteration.decode, samples)
                        for chunk in chunks:
                            if sample_relay and chunk.sample:
                                self._chunk_steps += 1
                                continue
                            key = chunk.request_id
                            request = self.scheduler.get(key)
                            completed = self.scheduler.complete_chunk(chunk, samples.get(key), shared_kv=not ep_local)
                            self._chunk_steps += 1
                            self._publish({key: request} if chunk.sample else {}, completed)
                        if sample_relay:
                            pending = self.scheduler.submit_prefill(chunks, ticket,
                                offset=len(iteration.decode.tasks) if joint else 0)
                            self._pending_decode = StepPlan(
                                (self._pending_decode.tasks if joint else ()) + pending.tasks)
                else:
                    plan = self.scheduler.plan()
                    if plan.tasks:
                        deferred_work = self._execute_step(plan)
                        executed = True
                if not executed and self._pending_decode is not None:
                    self._rpc('flush')
                if self._kv_residency is not None and not deferred_work:
                    self._sync_residency()
            self.rank_final = self._rpc("stats")
            park = self._park_on_close and all(r.get('resident', {}).get('weight') for r in self.rank_startup)
            self._send_all({"op": "park" if park else "close"})
            replies = self._receive_all(self.config.timeout)
            if park:
                if not all(r.get('state') == 'parked' for r in replies):
                    raise RuntimeError('incomplete resident group park')
                self.parked = replies
            self.state = "closed"
        except BaseException as exc:
            self._fail(exc)
        finally:
            if self.parked is None:
                self._stop_workers()
            if self._host_cache:
                self._host_cache.close()

    def _sync_residency(self):
        if not self.scheduler.has_work:
            self._kv_residency.reserve(())
        delta = self._kv_residency.take()
        if delta is not None:
            self._rpc('kv_residency', kv_residency=delta)

    def _execute_step(self, plan):
        if self.config.schedule.decode_relay and all(t.sample for t in plan.tasks):
            ticket = self._decode_ticket
            self._decode_ticket += 1
            self._rpc('execute', plan=plan, ticket=ticket)
            self._pending_decode = self.scheduler.submit_decode(
                plan, ticket, slot_by_request=self._slots.owners if self._slots else None,
                slot_stride=self._slots.capacity if self._slots else None)
            self._planned[len(plan.tasks)] = self._planned.get(len(plan.tasks), 0) + 1
            return True
        replies = self._rpc("execute", plan=plan)
        samples = ({key: token for reply in replies for key, token in reply['samples'].items()}
                   if self._slots is not None else replies[0]['samples'])
        self._complete_step(plan, samples)
        return False

    def _complete_step(self, plan, samples):
        sampled = {task.request_id: self.scheduler.get(task.request_id)
                   for task in plan.tasks if task.sample}
        completed = self.scheduler.complete(plan, samples)
        self._planned[len(plan.tasks)] = self._planned.get(len(plan.tasks), 0) + 1
        self._publish(sampled, completed)

    def enable_host_cache(self,mib,*,store=None,version=None,staging_mib=256):
        """Set the all-rank host prefix capacity at idle. Zero disables it."""
        from ember.cache.host_prefix import HostPrefix
        if mib and self._lora:
            raise ValueError('host KV caching requires an unmerged model')
        cache=HostPrefix(self,mib) if mib else None
        if store is not None:
            if cache is None:
                raise ValueError('external store needs an enabled host prefix cache')
            from ember.cache.external_prefix import ExternalPrefix
            cache.external=ExternalPrefix(self,store,version or getattr(self,'release_id',None),staging_mib)
        try:
            return self._diagnostic('kv_host',cache=cache)
        except BaseException:
            if cache:
                cache.close()
            raise

    def prefetch_kv(self,token_ids,*,recompute_ms=None,lead_ms=0,cache_salt=None):
        """Optional cost gate for disk reads. Zero restored tokens means serve normally."""
        if self._host_cache is None:
            raise RuntimeError('host prefix cache is disabled')
        cost={}
        if recompute_ms is not None or lead_ms:
            import math
            if any(type(v) not in (float,int) or not math.isfinite(v) or v<0 for v in (recompute_ms,lead_ms)):
                raise ValueError('expected nonnegative recompute and lead times in ms')
            ext=self._host_cache.external
            if not ext or not callable(getattr(ext.store,'candidate',None)):
                raise ValueError('cost-aware prefetch needs candidate lookup')
            cost=dict(recompute_ms=recompute_ms,lead_ms=lead_ms)
        return self._control_async('kv_prefetch',tokens=cache_tokens(tuple(token_ids),salt=cache_salt),cost=cost)

    def kv_layout(self):
        from ember.cache.transfer import KVLayout
        if not hasattr(self,'_transfer_layout'):
            self._transfer_layout = KVLayout.of(self)
        return self._transfer_layout

    def export_kv(self, token_ids, *, cache_salt=None):
        """Export a computed prefix from an idle engine. None means cache miss."""
        self.kv_layout()
        return self._diagnostic('kv_export',tokens=cache_tokens(tuple(token_ids),salt=cache_salt))

    def import_kv(self,ticket):
        """Restore a trusted local prefix, leaving the graph and scheduler intact."""
        ticket.check(self.kv_layout())
        return self._diagnostic('kv_install',ticket=ticket)

    def set_kv_budget_mib(self, mib=None):
        """At idle, limit physical KV per rank. None restores launch capacity."""
        if self.memory_budget is None or self.config.load_kv_groups:
            raise ValueError('resize requires a budgeted engine without fixed groups')
        from ember.cache.capacity_plan import capped_kv_budget
        budget = capped_kv_budget(self._kv_ceiling,mib)
        return self._diagnostic('kv_resize',budget=budget)

    def trim_kv_cache(self, target_mib=None):
        """At idle, evict cached prefixes and return unused physical KV backing."""
        if target_mib is not None:
            if self.memory_budget is None or target_mib < 0:
                raise ValueError('targeted KV reclamation requires a memory budget and nonnegative target')
            return self._diagnostic('kv_reclaim',target_mib=target_mib)
        return self._diagnostic('kv_trim')

    def kv_memory(self):
        """At idle, inspect virtual capacity and committed backing, keeping prefixes."""
        return self._diagnostic('kv_memory')

    def _publish(self, sampled, completed):
        now = time.perf_counter() if self.profile else 0.0
        for key, request in sampled.items():
            if self.profile:
                self._requests[key][1].append(now)
            if key in self._sinks:
                self._sinks[key].put(tuple(request.generated))
        for request in completed:
            key = request.request_id
            future, sampler = self._detach(key)
            if self.profile:
                submitted, times = self._requests.pop(key)
                self.completed_metrics.append({"request_id": key, "ttft_seconds": times[0] - submitted,
                                               "total_seconds": now - submitted,
                                               "token_intervals_seconds": [b-a for a,b in zip(times,times[1:])]})
            if getattr(future, 'deadline', None) and time.perf_counter_ns() >= future.deadline:
                future.set_exception(TimeoutError('generation deadline exceeded'))
                continue
            result = {"request_id":key, "token_ids":request.generated,
                      "text":self.tokenizer.decode(request.generated,skip_special_tokens=True)}
            if sampler:
                if sampler.error is not None:
                    future.set_exception(sampler.error)
                    continue
                try:
                    result = sampler.result(result)
                except Exception as exc:
                    future.set_exception(exc)
                    continue
            if self._host_cache:
                self._host_cache.remember(request)
            future.set_result(result)

    def _fail(self, exc):
        with self._lock:
            self._failure = exc
            self.state = "failed"
            futures = list(self._futures.values())
            self._futures.clear()
            while True:
                try:
                    items = self._queue.get_nowait()
                except queue.Empty:
                    break
                if items is not None:
                    if isinstance(items, dict):
                        futures.append(items["future"])
                        continue
                    for _, future, _, _ in items:
                        futures.append(future)
        # Future callbacks may submit/close; never invoke them under our lock.
        for future in futures:
            if not future.done():
                future.set_exception(exc)

    def execution_stats(self):
        return {"state": self.state, "world_size": self.config.world_size,
                "host_cache":self._host_cache.stats() if self._host_cache else None,
                "layout": asdict(self.layout),
                "communication": asdict(self.group_plan.communication),
                "experts": asdict(self.group_plan.experts),
                "expert_placement": "profile" if self.group_plan.expert_slots else "contiguous",
                "mixed_speculation": self.config.mixed_speculation,
                "mixed_lookahead": self.config.mixed_lookahead,
                "tail_steps": self._tail_steps, "tail_bonus": self._tail_bonus,
                "vision": self._vision,
                "quantization": self.identity['model'].get('quantization_config'),
                "lora_adapters": {k:v['digest'] for k,v in (self._adapters or {}).items()},
                "lora_slots": dict(self._adapter_slots or {}),
                "lora": self._lora['digest'] if self._lora else None,
                "attention_profile": self.attention_profile,
                "attention_backend": self.config.attention,
                "task_capability": task_capability(self.identity['model']['model_type'],
                                                   config=self.config,tp=self.layout.attention_tp),
                "model_adapter": self.config.adapter_spec or self.identity['model']['model_type'],
                "plan_source": ("archive" if self.saved_attention is not None else
                                "legacy" if self.config.mode == "load" else "resolved"),
                "scheduling_policy": asdict(self.config.schedule),
                "chunk_prefill_steps": self._chunk_steps,
                "graph_schedule": self.scheduler.graph_stats,
                "kv_preemptions": self.scheduler.preemptions,
                "prefix_hits": self.scheduler.prefix.hits,
                "prefix_hit_tokens": self.scheduler.prefix.hit_tokens,
                "cow_copies": self.scheduler.cow_copies,
                "admission_deferrals": self.scheduler.admission_deferrals,
                "lifetime_admission": self.scheduler.lifetime_admission,
                "lifetime_admissions": self.scheduler.lifetime_admissions,
                "decode_cost_boundaries": self.scheduler.decode_boundaries,
                "decode_cost_deferrals": self.scheduler.cost_deferrals,
                "admission": self._admission.stats() if self._admission else None,
                "admission_coalescing": getattr(self, '_admission_stats', {}),
                "reclaimed_kv_groups": self.scheduler.prefix.reclaimed_groups,
                "memory_budget": self.memory_budget,
                "startup_stages": self.startup_stages, "startup_seconds": self.startup_seconds,
                "planned_batch_sizes": dict(self._planned), "rank_startup": self.rank_startup,
                "bucket_ready_ranks": getattr(self, 'bucket_ready_ranks', {}),
                "rank_final": getattr(self, "rank_final", [])}

    def _confirm_lora(self, plan, reports):
        digest = plan['digest'] if plan else None
        if len(reports) != self.config.world_size or any(r['digest'] != digest for r in reports):
            raise RuntimeError('inconsistent LoRA activation across worker group')
        self._lora = plan

    def set_lora(self, directory=None):
        """Switch the whole idle replica, or restore the base model with None."""
        if self._adapters or self._adapter_slots is not None:
            raise ValueError('replica merge is unavailable with per-request adapters')
        plan = None
        if directory is not None:
            from ember.weights.lora import open_plan
            plan = open_plan(self.config.model, directory)
            if plan.get('base_format'):
                raise ValueError('quantized LoRA requires named request adapters')
        # The ordered idle command drains outstanding decode and clears prefix KV.
        return self._diagnostic('set_lora', adapter=plan)

    def validate_graphs(self):
        if self.config.mode == "eager":
            raise ValueError("no graphs in eager mode")
        return self._diagnostic("validate")

    def teacher_logits(self, token_ids, *, prefill_chunk_size=0):
        """Idle-only numerical diagnostic; does not accept or alter live requests."""
        if not token_ids or len(token_ids) > self.config.max_context:
            raise ValueError("invalid diagnostic context")
        if prefill_chunk_size < 0 or prefill_chunk_size > self.config.prefill_chunk_size:
            raise ValueError("diagnostic chunk exceeds configured prefill capacity")
        return self._diagnostic("teacher", tokens=list(token_ids), chunk_size=prefill_chunk_size)

    def expert_profile(self, token_ids):
        """Profile real shared-row prefill at idle. Like teacher_logits, clears cached prefixes."""
        c = self.config
        if (self.layout.ffn!='expert' or c.ep_attention_dp or
                c.prefill_graphs or not c.prefill_chunk_size or not token_ids or len(token_ids)>c.max_context):
            raise ValueError('expert profiling requires shared rows and eager chunked prefill')
        return self._diagnostic('teacher',tokens=list(token_ids),
                                chunk_size=c.prefill_chunk_size,expert_trace=True)

    def _diagnostic(self, op, **arguments):
        return self._control_async(op,**arguments).result()

    def _control_async(self,op,**arguments):
        future = Future()
        with self._lock:
            if self._closing or self._failure or self.state != "ready":
                raise RuntimeError("Distributed engine is unavailable")
            self._queue.put({"future": future, "op": op, "arguments": arguments})
        return future

    def profile_report(self):
        return {"startup_seconds": self.startup_seconds, "requests": list(self.completed_metrics),
                "scheduling": self._scheduling_profile.report() if self.profile and
                    hasattr(self, '_scheduling_profile') else None,
                "execution": self.execution_stats()}

    def close(self):
        with self._lock:
            if self._closing:
                return
            self._closing = True
            self._queue.put(None)
        if self._encoder is not None:
            self._encoder.close()
        self._thread.join(timeout=self.config.timeout + 10)
        if self._thread.is_alive():
            self._fail(TimeoutError("Distributed shutdown timed out"))
            self._stop_workers()
            self._thread.join(timeout=5)
        self._temporary.cleanup()
        if self._failure:
            raise RuntimeError("Distributed group failed during execution or shutdown") from self._failure
