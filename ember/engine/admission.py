"""Request registration, cancellation and idle batching for the coordinator."""
from concurrent.futures import CancelledError
import queue
import time


class RequestAdmission:
    """Admission operations confined to the engine's scheduling thread."""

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
