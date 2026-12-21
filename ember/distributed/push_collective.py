"""SGLang-derived push algorithm, Ember-owned resources and restore binding.

Only the kernel/JIT package is used; no SGLang Engine, distributed singleton,
IPC registration cache, or model runner participates in the lifecycle.
"""
from pathlib import Path
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm


from ember.execution.capabilities import SMALL_REDUCTION_BYTES


class PushReduction:
    limit_bytes = SMALL_REDUCTION_BYTES

    def __init__(self, group, rank, world_size, *, flat=False):
        from sglang.kernels.ops.communication.all_reduce import Communicator, PushPlane
        from sglang.kernels.jit.utils import load_jit, make_cpp_args
        import sglang.kernels
        self.rank, self.world_size = rank, world_size
        self.blocks = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        from .collective import flat_storage
        self.storage = flat_storage(2 * world_size * self.limit_bytes, torch.uint8, flat)
        self.handle = symm.rendezvous(self.storage, group.group_name)
        self.storage.zero_()
        self.views = [self.handle.get_buffer(r, (2 * world_size, self.limit_bytes), torch.uint8)
                      for r in range(world_size)]
        self.counter = torch.zeros(1, device='cuda', dtype=torch.int64)
        self.comm = Communicator(push=PushPlane(rank, world_size, workspaces=self.views,
                                counter=self.counter, default_blocks=self.blocks))
        args = make_cpp_args(torch.bfloat16, world_size)
        cls = f'sglang::EmberPush<{args}>'
        self.module = load_jit('ember_push_reduce', *args,
            cuda_files=[str(Path(__file__).parents[1]/'kernels/push_reduce.cuh')],
            extra_include_paths=[str(Path(sglang.kernels.__file__).parent/'jit/csrc')],
            cuda_wrappers=[('workspace_size',cls+'::workspace_size'),
                           ('initialize',cls+'::initialize'), ('run',cls+'::run')])
        self.table = torch.empty(self.module.workspace_size(), device='cuda', dtype=torch.uint8)
        self.module.initialize(self.comm, self.table, self.limit_bytes)
        torch.cuda.synchronize()
        dist.barrier(group)

    def reduce(self, value):
        output = torch.empty_like(value)
        self.module.run(value, output, self.table, self.rank, self.blocks)
        return output

    def pointers(self):
        # Only table VA is embedded in graph kernels. Its *contents* always
        # describe this process's current peers, including after fresh LOAD.
        return {'tp:push_table': self.table.data_ptr(), 'tp:push_counter':self.counter.data_ptr(),
                'tp:push_storage':self.storage.data_ptr()}

    def close(self):
        self.comm = None
        self.views.clear()
        self.handle = None
        self.storage = self.counter = self.table = None
