"""CPU coordinator with one independently bootstrapped process per GPU.

Only the coordinator schedules tokens. Every worker consumes the same ordered
StepPlan. Requests become visible only after a full-group readiness commit.
"""
from __future__ import annotations

from concurrent.futures import Future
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

from .scheduler import Request, Scheduler, StepPlan, TokenTask
from .tp_contract import TPConfig, commit_archive, model_identity, validate_archive
from .generation import StopTokens
from .model_adapter import validate_model_execution


class TensorParallelEngine:
    def __init__(self, config: TPConfig, *, tokenizer=None, log_dir=None, profile=False,
                 devices=None, cpu_plan=None, tokenizer_class_future=None):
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
        self._futures = {}
        self._sinks = {}
        self._requests = {}
        self._planned = {}
        self._ep_owner = {}
        self._chunk_steps = 0
        self._kv_residency = None
        self._pending_decode = None
        self._decode_ticket = 0
        self.memory_budget = None
        self.completed_metrics = []
        self.state = "preparing"
        self._temporary = tempfile.TemporaryDirectory(prefix="ember-tp-")
        self.log_dir = Path(log_dir or tempfile.mkdtemp(prefix="ember-tp-logs-"))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        try:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            if len(visible) < config.world_size or any(not value for value in visible):
                raise ValueError("set CUDA_VISIBLE_DEVICES explicitly to the allocated GPUs")
            self.devices = self.devices or tuple(visible[:config.world_size])
            if (len(self.devices) != config.world_size or len(set(self.devices)) != config.world_size
                    or any(device not in visible for device in self.devices)):
                raise ValueError("worker devices must be distinct allocated visible GPUs")
            self.worker_cpu_plan = {'rank_cpus':[None]*config.world_size,'bound':False}
            if config.worker_cpu_affinity:
                if cpu_plan is None:
                    from .worker_affinity import plan_worker_cpus
                    cpu_plan = plan_worker_cpus(self.devices)
                self.worker_cpu_plan = cpu_plan
            self.identity = {"configuration": config.compatibility(),
                             "model": model_identity(config.model)}
            validate_model_execution(config, self.identity['model'])
            if config.mode == "load":
                validate_archive(config.archive, self.identity)
            elif config.mode == "save":
                Path(config.archive).mkdir(parents=True, exist_ok=False)
            self.startup_stages = {}
            def prepare_tokenizer():
                nonlocal tokenizer
                stage = time.perf_counter()
                self.startup_stages['tokenizer_started_seconds'] = stage - started
                if tokenizer is None:
                    if tokenizer_class_future is None:
                        from transformers import AutoTokenizer
                    else:
                        AutoTokenizer = tokenizer_class_future.result()
                    tokenizer = AutoTokenizer.from_pretrained(config.model, local_files_only=True,
                                                              trust_remote_code=False)
                self.tokenizer = tokenizer
                self.stop_tokens = StopTokens(config.model, tokenizer.eos_token_id)
                self.startup_stages['tokenizer_seconds'] = time.perf_counter() - stage

            tokenizer_overlap = os.environ.get('EMBER_TOKENIZER_OVERLAP') == '1'
            if not tokenizer_overlap:
                prepare_tokenizer()
            self._start_workers()
            self.startup_stages['workers_dispatched_seconds'] = time.perf_counter() - started
            if tokenizer_overlap:
                prepare_tokenizer()
            self.rank_startup = self._receive_all(config.timeout)
            if any(reply.get("state") != "graphs_ready" for reply in self.rank_startup):
                raise RuntimeError("rank did not finish graph preparation")
            from .capacity_plan import agreed_kv_capacity
            self.num_blocks = agreed_kv_capacity(self.rank_startup)
            self.scheduler = Scheduler(max_batch=config.max_batch, max_context=config.max_context,
                                       block_size=config.block_size,
                                       num_blocks=self.num_blocks - config.ep_local_batch,
                                       paged_context=config.attention == 'flashinfer' and not config.decode_fusion)
            if config.ep_attention_dp:
                self._ep_dummies = tuple(
                    TokenTask(f'__ep_idle_{row}__', 0, 0,
                              (self.num_blocks - config.ep_local_batch + row) * config.block_size,
                              ((self.num_blocks - config.ep_local_batch + row) * config.block_size,),
                              1, False, (self.num_blocks - config.ep_local_batch + row,))
                    for row in range(config.ep_local_batch))
            if config.elastic_kv:
                from .kv_residency import KVResidencyTracker
                plans = [r['kv_residency'] for r in self.rank_startup]
                if any(p != plans[0] for p in plans[1:]):
                    raise ValueError('rank KV residency plans differ')
                self._kv_residency = KVResidencyTracker(plans[0]['blocks_per_group'])
                if config.device_memory_budget_mib:
                    from .capacity_plan import physical_kv_budget
                    self.memory_budget = physical_kv_budget(plans,
                        [r['budget_snapshot'] for r in self.rank_startup],
                        (config.load_device_memory_budget_mib or config.device_memory_budget_mib)*1024**2)
                    self.scheduler.configure_budget(self._kv_residency,self.memory_budget['kv_group_limit'])
                else:
                    self.scheduler.blocks.configure_residency(self._kv_residency)
            # Graphs may restore incrementally, but publish executable buckets
            # only after weights, runtime state and prefill are ready on all ranks.
            self.bucket_ready_ranks = {}
            if config.uses_init_plan:
                for reply in self.rank_startup:
                    for bucket in reply['graph_materialize'].get('bucket_restored_seconds', {}):
                        self.bucket_ready_ranks.setdefault(int(bucket), []).append(reply['rank'])
            if config.mode == "save":
                commit_archive(config.archive, self.identity, self.rank_startup)
            for connection,cpu in zip(self._connections,self.worker_cpu_plan['rank_cpus']):
                connection.send({"op":"commit_ready","host_cpu":cpu})
            ready = self._receive_all(config.timeout)
            if any(r.get("state") != "ready" for r in ready):
                raise RuntimeError("full-group readiness commit failed")
            for record,reply in zip(self.rank_startup,ready):
                record['host_cpu'] = reply['host_cpu']
            self.state = "ready"
            self.startup_seconds = time.perf_counter() - started
            self._thread = threading.Thread(target=self._work, name="ember-tp-scheduler", daemon=True)
            self._thread.start()
        except BaseException:
            self.state = "failed"
            self._stop_workers()
            self._temporary.cleanup()
            raise

    def _start_workers(self):
        if os.name != "posix":
            raise RuntimeError("TP workers require Linux inherited control descriptors")
        rendezvous = "file://" + (Path(self._temporary.name) / "rendezvous").as_posix()
        env = os.environ.copy()
        env.update(EMBER_TP_PARENT=str(os.getpid()), PYTHONUNBUFFERED="1",
                   CUDA_VISIBLE_DEVICES=",".join(self.devices))
        env.setdefault("OMP_NUM_THREADS", "1")
        if self.config.mode in ("save", "load"):
            spec = importlib.util.find_spec("foundry")
            if spec is None or spec.origin is None:
                raise RuntimeError("Foundry is required for SAVE/LOAD")
            hook = Path(spec.origin).parent / "libcuda_hook.so"
            if not hook.is_file():
                raise RuntimeError("Foundry driver hook missing")
            env["LD_PRELOAD"] = str(hook) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
            env["FOUNDRY_MODE"] = self.config.mode
        else:
            if "foundry" in env.get("LD_PRELOAD", "").lower():
                raise ValueError("native/eager coordinator must run without a Foundry preload")
            env.pop("FOUNDRY_MODE", None)
        for rank in range(self.config.world_size):
            log = (self.log_dir / f"rank_{rank}.log").open("w", encoding="utf-8")
            self._logs.append(log)
            parent, child = Pipe(duplex=True)
            try:
                process = subprocess.Popen([sys.executable, "-m", "ember.tp_worker", "--rank", str(rank),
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
        hellos = self._receive_all(self.config.timeout)
        if any(hello.get("pid") != process.pid for hello, process in zip(hellos, self._processes)):
            raise RuntimeError("invalid worker identity")
        self._send_all({"config": asdict(self.config), "identity": self.identity, "rendezvous": rendezvous})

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
                raise TimeoutError(f"TP group timed out; logs: {self.log_dir}")
            ready = wait(pending, timeout=min(remaining, 0.1))
            for connection in ready:
                rank = pending.pop(connection)
                reply = connection.recv()
                if reply.get("error"):
                    raise RuntimeError(f"TP rank {rank} failed:\n{reply['error']}")
                responses[rank] = reply
            if not ready:
                for rank in pending.values():
                    if self._processes[rank].poll() is not None:
                        raise RuntimeError(f"TP rank {rank} exited; see {self.log_dir / f'rank_{rank}.log'}")
        return [responses[r] for r in range(len(self._connections))]

    def _rpc(self, op, **kwargs):
        # One outstanding RPC. An accepted prefill may still submit/run kernels;
        # each worker fences it before acting on the next ordered command.
        if self._kv_residency is not None and 'kv_residency' not in kwargs:
            enters_decode = (op == 'prefill_batch' and any(c.sample for c in kwargs['chunks'])) or (
                op == 'execute' and any(t.sample and t.position + 1 ==
                    len(self.scheduler.get(t.request_id).prompt_tokens) for t in kwargs['plan'].tasks))
            if enters_decode:
                self._kv_residency.reserve(self.scheduler.decode_lookahead_groups())
            elif not self.scheduler.has_work:
                self._kv_residency.reserve(())
            delta = self._kv_residency.take()
            if delta is not None:
                kwargs['kv_residency'] = delta
        if op == 'execute' and self.config.ep_attention_dp:
            plan = kwargs['plan']
            local_batch = self.config.ep_local_batch
            for task in plan.tasks:
                if task.request_id not in self._ep_owner:
                    occupied = set(self._ep_owner.values())
                    self._ep_owner[task.request_id] = next(
                        rank * local_batch + row
                        for row in range(local_batch)
                        for rank in range(self.config.world_size)
                        if rank * local_batch + row not in occupied)
            rows = max(self._ep_owner[task.request_id] % local_batch + 1
                       for task in plan.tasks)
            rows = 1 << (rows - 1).bit_length()
            for rank, connection in enumerate(self._connections):
                local = list(self._ep_dummies[:rows])
                for task in plan.tasks:
                    slot = self._ep_owner[task.request_id]
                    if slot // local_batch == rank:
                        local[slot % local_batch] = task
                connection.send({'op': op, **kwargs,
                                 'plan': StepPlan(tuple(local), plan.copies)})
        else:
            self._send_all({"op": op, **kwargs})
        replies = self._receive_all(self.config.timeout)
        if self._pending_decode is not None:
            pending, self._pending_decode = self._pending_decode, None
            tokens = ({key: token for reply in replies for key, token in reply['completed'].items()}
                      if self.config.ep_decode_relay else replies[0]['completed'])
            sampled, completed = self.scheduler.resolve_decode(pending, tokens)
            self._publish(sampled, completed)
        return replies

    def submit_many(self, prompts, max_new_tokens=32, *, stream_sinks=None):
        tokenized = []
        for prompt in prompts:
            if not isinstance(prompt, str) or not prompt:
                raise ValueError("prompt must be a non-empty string")
            tokenized.append(self.tokenizer.encode(prompt, add_special_tokens=True))
        return self.submit_token_ids(tokenized, max_new_tokens, stream_sinks=stream_sinks)

    def submit_token_ids(self, prompts, max_new_tokens=32, *, stream_sinks=None):
        """Accept already-tokenized prompts through the same request/EOS queue."""
        items = []
        if stream_sinks is None:
            stream_sinks = [None] * len(prompts)
        if len(prompts) != len(stream_sinks):
            raise ValueError("stream sink count differs")
        for prompt, sink in zip(prompts, stream_sinks):
            request = Request(uuid.uuid4().hex, tuple(prompt), max_new_tokens,
                              eos_token_id=self.stop_tokens.resolve(self.tokenizer.eos_token_id))
            items.append((request, Future(), sink, time.perf_counter() if self.profile else 0.0))
        with self._lock:
            if self._closing or self._failure or self.state != "ready":
                raise RuntimeError("TP engine is unavailable") from self._failure
            self._queue.put(items)
        return [item[1] for item in items]

    def generate(self, prompt, max_new_tokens=32):
        return self.submit_many([prompt], max_new_tokens)[0].result()

    def generate_many(self, prompts, max_new_tokens=32):
        return [future.result() for future in self.submit_many(prompts, max_new_tokens)]

    def generate_stream(self, prompt, max_new_tokens=32, *, prompt_token_ids=None):
        sink = queue.SimpleQueue()
        if prompt_token_ids is None:
            future = self.submit_many([prompt], max_new_tokens, stream_sinks=[sink])[0]
        else:
            future = self.submit_token_ids([prompt_token_ids], max_new_tokens, stream_sinks=[sink])[0]
        future.add_done_callback(lambda _: sink.put(None))
        def events():
            while (tokens := sink.get()) is not None:
                yield list(tokens)
            future.result()
        return events()

    def _admit(self, items):
        if isinstance(items, dict):
            future = items["future"]
            if not future.set_running_or_notify_cancel():
                return
            if self.scheduler.has_work:
                future.set_exception(RuntimeError("diagnostic requires an idle engine"))
                return
            try:
                if items.get('op') == 'kv_reclaim':
                    target = items['arguments']['target_mib']*1024**2
                    group_bytes = self.rank_startup[0]['kv_residency']['group_bytes']
                    self.scheduler.prefix.reclaim_to_groups(target//group_bytes)
                    future.set_result(self._rpc('kv_memory'))
                    return
                if items.get('op') != 'kv_memory':
                    self.scheduler.prefix.clear()  # Diagnostics overwrite physical KV.
                future.set_result(self._rpc(items.get("op", "validate"), **items.get("arguments", {})))
            except BaseException as exc:
                future.set_exception(exc)
                raise
            return
        for request, future, sink, submitted in items:
            if not future.set_running_or_notify_cancel():
                continue
            try:
                self.scheduler.submit(request)
                self._futures[request.request_id] = future
                if self.profile:
                    self._requests[request.request_id] = (submitted, [])
                if sink is not None:
                    self._sinks[request.request_id] = sink
            except Exception as exc:
                future.set_exception(exc)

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
                if not extended and target >= 8 and count >= target // 2:
                    deadline = started + 2 * self.config.admission_window_ms / 1000
                    extended = True
                    continue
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
        draining = False
        if self.profile:
            from .scheduling_profile import SchedulingProfile
            self._scheduling_profile = SchedulingProfile(self.config)
        try:
            while True:
                if not self.scheduler.has_work and self._pending_decode is not None:
                    self._rpc('flush')
                if not self.scheduler.has_work:
                    if draining:
                        break
                    try:
                        items = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        if any(process.poll() is not None for process in self._processes):
                            raise RuntimeError("TP worker exited while the engine was idle")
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
                if not self.scheduler.has_work:
                    continue
                deferred_work = False
                executed = False
                if self.config.prefill_chunk_size:
                    if self.profile:
                        plan_started = time.perf_counter_ns()
                    iteration = self.scheduler.plan_iteration(
                        token_budget=self.scheduler.max_batch + self.config.prefill_chunk_size,
                        chunk_size=self.config.prefill_chunk_size,
                        coalesce_tokens=self.config.prefill_capacity if self.config.coalesce_prefill else 0,
                        mixed_prefill_tokens=self.config.mixed_prefill_tokens,
                        batch_token_budget=self.config.batch_token_budget)
                    if self.profile:
                        self._scheduling_profile.record(iteration, time.perf_counter_ns() - plan_started)
                    joint = (self.config.prefill_decode_overlap and iteration.decode.tasks and iteration.prefills
                             and all(t.sample for t in iteration.decode.tasks))
                    mixed = joint and self.config.mixed_forward
                    if iteration.decode.tasks and not joint:
                        deferred_work = self._execute_step(StepPlan(iteration.decode.tasks, iteration.copies))
                        executed = True
                    if iteration.prefills:
                        chunks = iteration.prefills
                        copies = iteration.copies if joint or not iteration.decode.tasks else ()
                        arguments = {}
                        sample_relay = self.config.prefill_token_relay and any(c.sample for c in chunks)
                        if joint or sample_relay:
                            ticket = self._decode_ticket
                            self._decode_ticket += 1
                        if joint:
                            arguments = {'mixed_decode' if mixed else 'decode_plan': iteration.decode, 'ticket': ticket}
                        if sample_relay or mixed:
                            arguments['prefill_ticket'] = ticket
                        dispatch_chunks = chunks
                        if mixed:
                            from .mixed_forward import mixed_chunks
                            dispatch_chunks = mixed_chunks(iteration.decode, chunks)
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
                        for chunk in chunks:
                            if sample_relay and chunk.sample:
                                self._chunk_steps += 1
                                continue
                            key = chunk.request_id
                            request = self.scheduler.get(key)
                            completed = self.scheduler.complete_chunk(chunk, replies[0]["samples"].get(key))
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
                    if not self.scheduler.has_work:
                        self._kv_residency.reserve(())
                    delta = self._kv_residency.take()
                    if delta is not None:
                        self._rpc('kv_residency', kv_residency=delta)
            self.rank_final = self._rpc("stats")
            self._send_all({"op": "close"})
            self._receive_all(self.config.timeout)
            self.state = "closed"
        except BaseException as exc:
            self._fail(exc)
        finally:
            self._stop_workers()

    def _execute_step(self, plan):
        if (self.config.decode_fastpath or self.config.ep_decode_relay) and all(t.sample for t in plan.tasks):
            ticket = self._decode_ticket
            self._decode_ticket += 1
            self._rpc('execute', plan=plan, ticket=ticket)
            self._pending_decode = self.scheduler.submit_decode(
                plan, ticket, slot_by_request=self._ep_owner if self.config.ep_decode_relay else None,
                slot_stride=self.config.world_size * self.config.ep_local_batch
                if self.config.ep_decode_relay else None)
            self._planned[len(plan.tasks)] = self._planned.get(len(plan.tasks), 0) + 1
            return True
        replies = self._rpc("execute", plan=plan)
        samples = ({key: token for reply in replies for key, token in reply['samples'].items()}
                   if self.config.ep_attention_dp else replies[0]['samples'])
        sampled = {task.request_id: self.scheduler.get(task.request_id)
                   for task in plan.tasks if task.sample}
        completed = self.scheduler.complete(plan, samples)
        self._planned[len(plan.tasks)] = self._planned.get(len(plan.tasks), 0) + 1
        self._publish(sampled, completed)
        return False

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
            self._ep_owner.pop(key, None)
            self._sinks.pop(key, None)
            if self.profile:
                submitted, times = self._requests.pop(key)
                self.completed_metrics.append({"request_id": key, "ttft_seconds": times[0] - submitted,
                                               "total_seconds": now - submitted,
                                               "token_intervals_seconds": [b-a for a,b in zip(times,times[1:])]})
            self._futures.pop(key).set_result({"request_id": key, "token_ids": request.generated,
                "text": self.tokenizer.decode(request.generated, skip_special_tokens=True)})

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

    def execution_stats(self):
        return {"state": self.state, "world_size": self.config.world_size,
                "chunk_prefill_steps": self._chunk_steps,
                "kv_preemptions": self.scheduler.preemptions,
                "prefix_hits": self.scheduler.prefix.hits,
                "prefix_hit_tokens": self.scheduler.prefix.hit_tokens,
                "cow_copies": self.scheduler.cow_copies,
                "admission_deferrals": self.scheduler.admission_deferrals,
                "admission_coalescing": getattr(self, '_admission_stats', {}),
                "reclaimed_kv_groups": self.scheduler.prefix.reclaimed_groups,
                "memory_budget": self.memory_budget,
                "planned_batch_sizes": dict(self._planned), "rank_startup": self.rank_startup,
                "bucket_ready_ranks": getattr(self, 'bucket_ready_ranks', {}),
                "rank_final": getattr(self, "rank_final", [])}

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

    def _diagnostic(self, op, **arguments):
        future = Future()
        with self._lock:
            if self._closing or self._failure or self.state != "ready":
                raise RuntimeError("TP engine is unavailable")
            self._queue.put({"future": future, "op": op, "arguments": arguments})
        return future.result()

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
        self._thread.join(timeout=self.config.timeout + 10)
        if self._thread.is_alive():
            self._fail(TimeoutError("TP shutdown timed out"))
            self._stop_workers()
            self._thread.join(timeout=5)
        self._temporary.cleanup()
        if self._failure:
            raise RuntimeError("TP group failed during execution or shutdown") from self._failure
