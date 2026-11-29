"""Opt-in observation of the TP2 push workspace; does not repair any state."""
import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path


def validate_topology(parallel, capability):
    expected = dict(tp_size=2, pp_size=1, dp_size=1, attn_dp_size=1,
                    attn_cp_size=1, dcp_size=1, nnodes=1, moe_ep_size=1)
    if capability != (9, 0) or any(getattr(parallel, key) != value
                                  for key, value in expected.items()):
        raise RuntimeError('Custom push probe only supports single-node SM90 TP2 without PP/DP/CP/EP')


@contextmanager
def guard_push_dispatch(comm, bf16, capturing=lambda: True):
    """Reject an unsupported collective before capture launches it; restore methods."""
    names = ('should_custom_ar', 'custom_all_reduce')
    missing = object()
    saved = {name: comm.__dict__.get(name, missing) for name in names}
    original_should, original_reduce = comm.should_custom_ar, comm.custom_all_reduce
    sizes = set()

    def check(tensor):
        nbytes = tensor.numel() * tensor.element_size()
        if tensor.dtype != bf16 or not comm.uses_one_shot_push(nbytes):
            raise RuntimeError(f'Custom push probe rejects dtype/algorithm for {nbytes} bytes')
        sizes.add(nbytes)

    def should(tensor):
        if not capturing():
            return original_should(tensor)
        check(tensor)
        if not original_should(tensor):
            raise RuntimeError('Custom push probe rejects communication fallback')
        return True

    def reduce(tensor):
        if capturing():
            check(tensor)
        return original_reduce(tensor)

    comm.should_custom_ar, comm.custom_all_reduce = should, reduce
    try:
        yield sizes
    finally:
        for name, value in saved.items():
            if value is missing:
                delattr(comm, name)
            else:
                setattr(comm, name, value)


@contextmanager
def probe_scope(phase, kind):
    if os.environ.get('EMBER_FOUNDRY_CUSTOM_AR_PROBE') != '1':
        yield
        return
    from foundry.integration.sglang.config import get_graph_extension_mode, get_config
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
    from sglang.srt.runtime_context import get_parallel
    import torch

    if phase != 'decode' or kind != 'target_decode':
        raise RuntimeError('Custom AR probe only supports target decode')
    comm = get_tp_group().ca_comm
    if not isinstance(comm, CustomAllReduceV2) or comm.disabled or comm.world_size != 2:
        raise RuntimeError('Custom AR probe requires an active v2 TP2 communicator')
    validate_topology(get_parallel(), torch.cuda.get_device_capability(comm.device))
    ws = comm._lease._workspace
    if not ws.finalized or ws.multinode:
        raise RuntimeError('Custom AR probe requires a finalized single-node workspace')
    if comm._pending_graph_inputs or comm._num_registered_rows:
        raise RuntimeError('Custom AR probe requires an empty graph-input table')

    def record(stage):
        data = dict(stage=stage, mode=get_graph_extension_mode().value,
                    rank=comm.rank, slots=[t.data_ptr() for t in ws.data.push_slots],
                    epoch=ws.control.epoch.data_ptr(), slot_bytes=ws.capacity.push_slot_bytes,
                    multicast=ws.data.push_mc, table=comm._peer_ptr_table.data_ptr(),
                    pending=len(comm._pending_graph_inputs), rows=comm._num_registered_rows)
        logging.getLogger(__name__).warning('[Ember AR probe] %s', json.dumps(data))
        return data
    before = record('before')
    if get_graph_extension_mode().value == 'load':
        from experiments.inspect_sglang_push_archive import validate_rank_archive
        checked = validate_rank_archive(Path(get_config().workspace_dir), before)
        logging.getLogger(__name__).warning('[Ember push LOAD guard] %s', json.dumps(checked))
    with guard_push_dispatch(comm, torch.bfloat16, torch.cuda.is_current_stream_capturing) as sizes:
        yield
    record('after')
    if comm._pending_graph_inputs or comm._num_registered_rows:
        raise RuntimeError('Probe encountered graph-input registration; push-only assumption failed')
    if get_graph_extension_mode().value == 'save':
        from experiments.inspect_sglang_push_archive import validate_rank_archive
        checked = validate_rank_archive(Path(get_config().workspace_dir), before)
        logging.getLogger(__name__).warning('[Ember push SAVE guard] %s', json.dumps(checked))
    logging.getLogger(__name__).warning('[Ember push dispatch guard] %s', json.dumps({
        'rank': comm.rank, 'checked_input_bytes': sorted(sizes),
        'mode': get_graph_extension_mode().value,
        'capture_only': True,
    }))
