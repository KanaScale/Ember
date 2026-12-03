"""Install selected representative SAVE tracing in an opt-in worker only."""
import os

if os.environ.get('EMBER_TRACE_GRAPH63_MISSING') == '1':
    from contextlib import contextmanager
    from experiments import foundry_tp4_pull_probe as _probe
    from trace_selected_calls_20261201 import trace_scope as _missing_scope

    _original_scope = _probe.probe_scope

    @contextmanager
    def _trace_probe_scope(*args, **kwargs):
        with _missing_scope(), _original_scope(*args, **kwargs):
            yield

    _probe.probe_scope = _trace_probe_scope
