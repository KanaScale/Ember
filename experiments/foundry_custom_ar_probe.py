"""Opt-in observation of the TP2 push workspace; does not repair any state."""
import json
import logging
import os
from contextlib import contextmanager


@contextmanager
def probe_scope(phase, kind):
    if os.environ.get('EMBER_FOUNDRY_CUSTOM_AR_PROBE') != '1':
        yield
        return
    from foundry.integration.sglang.config import get_graph_extension_mode
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2

    if phase != 'decode' or kind != 'target_decode':
        raise RuntimeError('Custom AR probe only supports target decode')
    comm = get_tp_group().ca_comm
    if not isinstance(comm, CustomAllReduceV2) or comm.disabled or comm.world_size != 2:
        raise RuntimeError('Custom AR probe requires an active v2 TP2 communicator')
    ws = comm._lease._workspace
    if not ws.finalized or ws.multinode:
        raise RuntimeError('Custom AR probe requires a finalized single-node workspace')

    def record(stage):
        data = dict(stage=stage, mode=get_graph_extension_mode().value,
                    rank=comm.rank, slots=[t.data_ptr() for t in ws.data.push_slots],
                    epoch=ws.control.epoch.data_ptr(), slot_bytes=ws.capacity.push_slot_bytes,
                    multicast=ws.data.push_mc, table=comm._peer_ptr_table.data_ptr(),
                    pending=len(comm._pending_graph_inputs), rows=comm._num_registered_rows)
        logging.getLogger(__name__).warning('[Ember AR probe] %s', json.dumps(data))
    record('before')
    yield
    record('after')
    if comm._pending_graph_inputs or comm._num_registered_rows:
        raise RuntimeError('Probe encountered graph-input registration; push-only assumption failed')
