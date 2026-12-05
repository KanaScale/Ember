"""Record/replay real driver events under a backend-declared contract."""
import json
import os

import torch


def configure_runtime():
    """Fix Ember's qualified policy at the Foundry boundary, not in CLI knobs."""
    os.environ.update(FOUNDRY_PER_GRAPH_READY='1', FOUNDRY_EXEC_POOL_PREWARM='1',
                      FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0',
                      FOUNDRY_KERNEL_ATTR_COPY='1', FOUNDRY_KERNEL_ATTR_VERIFY='0')


def record_initialization(warmup, contract):
    start_offset = torch.ops.foundry.get_current_alloc_offset()
    torch.ops.foundry.native_record_begin()
    try:
        warmup()
    except BaseException:
        torch.ops.foundry.native_record_abort()
        raise
    memory = json.loads(torch.ops.foundry.init_record_end())
    memory['start_offset'] = start_offset
    return {"version": 2, "contract": contract.identity(), "memory": memory}


def restore_initialization(plan, contract):
    if plan.get("version") != 2 or plan.get("contract") != contract.identity():
        raise ValueError("unsupported or incompatible RestoreInitPlan contract; create a new SAVE")
    torch.ops.foundry.init_record_replay(json.dumps(plan["memory"]))
