"""Injected only by import_attribution. Observe importlib intervals without changing resolution."""
import _thread
import atexit
import importlib._bootstrap as bootstrap
import os
import sys
from time import perf_counter_ns as now


def install(root):
    main = _thread.get_ident()
    start = now()
    events = []
    marks = []
    original = bootstrap._find_and_load
    finished = False

    def mark(event, *args):
        marks.append((now(), event, *args))

    def flush():
        nonlocal finished
        if finished:
            return
        finished = True
        bootstrap._find_and_load = original
        if len(events) < 100:
            return
        import json
        pid = os.getpid()
        with open(f'{root}/imports-{pid}.json', 'w') as out:
            json.dump(dict(main=main, start=start, pid=pid, argv=sys.argv[:4],
                           marks=marks, events=events), out, separators=(',', ':'))

    def hook_process(cls):
        launch, child = cls.start, cls._bootstrap
        def spawn(self, *args, **kwargs):
            name = getattr(self._target, '__name__', '')
            t = now()
            result = launch(self, *args, **kwargs)
            mark('spawn', self.pid, name, t)
            return result
        def entry(self, *args, **kwargs):
            mark('child', getattr(self._target, '__name__', ''))
            return child(self, *args, **kwargs)
        cls.start, cls._bootstrap = spawn, entry

    def hook_send(cls):
        send = cls.send
        def report(self, obj):
            caller = sys._getframe(1)
            if caller.f_code.co_name == 'run_scheduler_process':
                mark('receipt', caller.f_locals['tp_rank'])
            elif isinstance(obj, dict) and obj.get('state') == 'graphs_ready' and 'rank' in obj:
                mark('receipt', obj['rank'])
            else:
                return send(self, obj)
            result = send(self, obj)
            cls.send = send
            flush()
            return result
        cls.send = report

    def measured(name, importer):
        t = now()
        try:
            mod = original(name, importer)
        finally:
            events.append((t, now(), _thread.get_ident(), name))
        if name == 'multiprocessing.process' and not hasattr(mod, '_trace_start'):
            mod._trace_start = True
            hook_process(mod.BaseProcess)
        if name == 'multiprocessing.connection' and not hasattr(mod, '_trace_send'):
            mod._trace_send = True
            hook_send(mod.Connection)
        return mod

    atexit.register(flush)
    bootstrap._find_and_load = measured


if os.environ.get('EMBER_ATTRIBUTION_DIR'):
    install(os.environ['EMBER_ATTRIBUTION_DIR'])
