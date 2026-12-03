"""Explicit TP4 SAVE observation and guarded LOAD registration in an rc5 overlay."""
from contextlib import contextmanager
import json
import logging
import os
import hashlib
import inspect
import time
from pathlib import Path


@contextmanager
def observe_registration(comm, destination, observation):
    missing = object()
    previous = comm.__dict__.get('_register_graph_inputs', missing)
    original = comm._register_graph_inputs
    calls = []

    def register():
        record = dict(start_row=comm._num_registered_rows,
                      inputs=[list(pair) for pair in comm._pending_graph_inputs],
                      completed=False)
        calls.append(record)
        destination.write_text(json.dumps(dict(observation=observation, calls=calls), indent=2))
        original()
        record.update(completed=True, end_row=comm._num_registered_rows,
                      pending_after=len(comm._pending_graph_inputs))
        destination.write_text(json.dumps(dict(observation=observation, calls=calls), indent=2))

    comm._register_graph_inputs = register
    try:
        yield calls
    finally:
        if previous is missing:
            delattr(comm, '_register_graph_inputs')
        else:
            comm._register_graph_inputs = previous


@contextmanager
def restore_registration(comm, saved_calls, before_register=lambda count: None, timings=None):
    missing = object()
    previous = comm.__dict__.get('_register_graph_inputs', missing)
    original = comm._register_graph_inputs
    completed = []

    def register():
        index = len(completed)
        if index >= len(saved_calls):
            raise RuntimeError('LOAD has an extra graph-input registration call')
        saved = saved_calls[index]
        if (not saved['completed'] or comm._pending_graph_inputs
                or comm._num_registered_rows != saved['start_row']):
            raise RuntimeError('LOAD registration state differs from SAVE')
        before_register(len(saved['inputs']))
        started = time.monotonic()
        comm._pending_graph_inputs.extend(tuple(pair) for pair in saved['inputs'])
        original()
        if timings is not None:
            timings['native_registration_seconds'] = (
                timings.get('native_registration_seconds', 0) + time.monotonic() - started)
        if comm._pending_graph_inputs or comm._num_registered_rows != saved['end_row']:
            raise RuntimeError('LOAD did not register the complete saved input list')
        completed.append(index)

    comm._register_graph_inputs = register
    try:
        yield completed
        if len(completed) != len(saved_calls):
            raise RuntimeError('LOAD skipped saved graph-input registration')
    finally:
        if previous is missing:
            delattr(comm, '_register_graph_inputs')
        else:
            comm._register_graph_inputs = previous


def validate_workspace(saved, current):
    # Multicast fields are not read by the verified graph-input/push kernels.
    keys = ('schema_version', 'rank', 'world_size', 'communicator_source_sha256',
            'table', 'table_shape', 'push_slots', 'epoch', 'slot_bytes', 'pull_buffers', 'semaphores')
    changed = [key for key in keys if saved[key] != current[key]]
    if changed:
        raise RuntimeError(f'LOAD communication state differs from SAVE: {changed}')


@contextmanager
def probe_scope(phase, kind):
    if os.environ.get('EMBER_FOUNDRY_CUSTOM_AR_PROBE') != '1':
        yield
        return
    from foundry.integration.sglang.config import get_graph_extension_mode, get_config
    mode = get_graph_extension_mode().value
    observe = os.environ.get('EMBER_FOUNDRY_TP4_PULL_OBSERVE') == '1'
    restore = os.environ.get('EMBER_FOUNDRY_TP4_PULL_RESTORE') == '1'
    if observe == restore:
        raise RuntimeError('choose exactly one TP4 observation or restoration opt-in')
    if observe and mode != 'save':
        raise RuntimeError('TP4 pull observation forbids LOAD')
    if restore and mode != 'load':
        raise RuntimeError('TP4 restoration only accepts an independent LOAD')
    if phase != 'decode' or kind != 'target_decode':
        raise RuntimeError('TP4 observation only supports target decode')
    import torch
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
    comm = get_tp_group().ca_comm
    expected = dict(tp_size=4, pp_size=1, dp_size=1, attn_dp_size=1,
                    attn_cp_size=1, dcp_size=1, nnodes=1, moe_ep_size=1)
    if (not isinstance(comm, CustomAllReduceV2) or comm.disabled or comm.world_size != 4
            or any(getattr(get_parallel(), k) != v for k, v in expected.items())
            or torch.cuda.get_device_capability(comm.device) != (9, 0)
            or not comm._supports_graph_inputs or comm.forced_algo is not None):
        raise RuntimeError('TP4 observation requires native single-node SM90 v2 TP4')
    ws = comm._lease._workspace
    if (not ws.finalized or ws.multinode or comm._num_registered_rows
            or comm._pending_graph_inputs):
        raise RuntimeError('TP4 observation requires fresh finalized communication state')
    source = Path(inspect.getfile(CustomAllReduceV2))
    observation = dict(schema_version=1, rank=comm.rank, world_size=4,
                       communicator_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                       table=comm._peer_ptr_table.data_ptr(),
                       table_shape=list(comm._peer_ptr_table.shape),
                       push_slots=[t.data_ptr() for t in ws.data.push_slots],
                       epoch=ws.control.epoch.data_ptr(), slot_bytes=ws.capacity.push_slot_bytes,
                       pull_buffers=[t.data_ptr() for t in ws.data.pull_buffers],
                       semaphores=[t.data_ptr() for t in ws.control.semaphores],
                       pull_mc=ws.data.pull_mc, semaphore_mc=ws.control.semaphore_mc)
    destination = Path(get_config().workspace_dir) / 'ember-tp4-pull-observation.json'
    if observe:
        from experiments.trace_model_gemm_calls import trace_scope
        from experiments.trace_graph63_missing_calls import trace_scope as missing_trace_scope
        with observe_registration(comm, destination, observation) as calls, missing_trace_scope(), trace_scope():
            yield
        if not calls or not any(c['inputs'] for c in calls) or not all(c['completed'] for c in calls):
            raise RuntimeError('SAVE did not complete graph input registration')
        logging.getLogger(__name__).warning('[Ember TP4 observation] %s', json.dumps(dict(
            rank=comm.rank, registered_rows=comm._num_registered_rows, path=str(destination))))
    else:
        from experiments.inspect_sglang_tp4_archive import inspect_rank
        started = time.monotonic()
        audit = inspect_rank(destination.parent, binary=os.environ.get('EMBER_FOUNDRY_BINARY_AUDIT') == '1')
        saved = json.loads(destination.read_text())
        validate_workspace(saved['observation'], observation)
        timings = dict(archive_audit_seconds=time.monotonic() - started,
                       empty_table_check_seconds=0)

        def require_empty_table(count):
            started = time.monotonic()
            start = comm._num_registered_rows
            rows = comm._peer_ptr_table[start:start + count].cpu().tolist()
            if any(value for row in rows for value in row):
                raise RuntimeError('LOAD table was unexpectedly populated before registration')
            timings['empty_table_check_seconds'] += time.monotonic() - started
            logging.getLogger(__name__).warning('[Ember TP4 empty table] %s', json.dumps(dict(
                rank=comm.rank, start_row=start, rows=count)))

        from experiments.semantic_decode_preparation import preparation_scope
        with restore_registration(comm, saved['calls'], require_empty_table, timings), preparation_scope():
            yield
        started = time.monotonic()
        inputs = [pair for call in saved['calls'] for pair in call['inputs']]
        rows = comm._peer_ptr_table[:len(inputs)].cpu().tolist()
        if any(len(row) != 4 or not all(row) or row[comm.rank] != inputs[i][0]
               for i, row in enumerate(rows)):
            raise RuntimeError('rebuilt peer table has missing entries or wrong local inputs')
        timings['rebuilt_table_check_seconds'] = time.monotonic() - started
        logging.getLogger(__name__).warning('[Ember TP4 LOAD guard] %s', json.dumps(dict(
            rank=comm.rank, registered_rows=comm._num_registered_rows, archive=audit,
            local_inputs_match=True, peer_entries_nonzero=True,
            table_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest())))
        logging.getLogger(__name__).warning('[Ember TP4 preparation timing] %s', json.dumps(dict(
            rank=comm.rank, **timings)))
