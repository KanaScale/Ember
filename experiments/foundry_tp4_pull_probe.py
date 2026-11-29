"""SAVE-only observation in a separate rc5 overlay; never permits LOAD replay."""
from contextlib import contextmanager
import json
import logging
import os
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
def probe_scope(phase, kind):
    if os.environ.get('EMBER_FOUNDRY_CUSTOM_AR_PROBE') != '1':
        yield
        return
    from foundry.integration.sglang.config import get_graph_extension_mode, get_config
    if os.environ.get('EMBER_FOUNDRY_TP4_PULL_OBSERVE') != '1':
        raise RuntimeError('TP4 overlay requires explicit SAVE-only observation')
    if get_graph_extension_mode().value != 'save':
        raise RuntimeError('TP4 pull observation forbids LOAD; table restoration is not implemented')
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
    observation = dict(rank=comm.rank, world_size=4,
                       table=comm._peer_ptr_table.data_ptr(),
                       table_shape=list(comm._peer_ptr_table.shape),
                       push_slots=[t.data_ptr() for t in ws.data.push_slots],
                       epoch=ws.control.epoch.data_ptr(), slot_bytes=ws.capacity.push_slot_bytes,
                       pull_buffers=[t.data_ptr() for t in ws.data.pull_buffers],
                       semaphores=[t.data_ptr() for t in ws.control.semaphores],
                       pull_mc=ws.data.pull_mc, semaphore_mc=ws.control.semaphore_mc)
    destination = Path(get_config().workspace_dir) / 'ember-tp4-pull-observation.json'
    with observe_registration(comm, destination, observation) as calls:
        yield
    if not calls or not any(c['inputs'] for c in calls) or not all(c['completed'] for c in calls):
        raise RuntimeError('SAVE did not complete graph input registration')
    logging.getLogger(__name__).warning('[Ember TP4 observation] %s', json.dumps(dict(
        rank=comm.rank, registered_rows=comm._num_registered_rows, path=str(destination))))
