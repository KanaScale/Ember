"""One serial worker owns graph scratch; outputs are borrowed until next replay."""


class _BorrowedCUDAStorage:
    def __init__(self, tensor, graph):
        self.owner = graph
        self.__cuda_array_interface__ = {
            'shape': (tensor.numel() * tensor.element_size(),), 'strides': None,
            'typestr': '|u1', 'data': (tensor.data_ptr(), False), 'version': 3}


class GraphMemory:
    def __init__(self, mode, *, shared=True):
        import torch
        # LOAD restores the recorded pool addresses through the existing Runtime.
        self.shared = shared
        self.pool = torch.cuda.graph_pool_handle() if mode == 'save' and shared else None

    def register_resources(self, resources):
        resources.contract('graph_memory', {
            'version': 1, 'allocation': 'shared-capture-pool' if self.shared else 'per-graph-pool',
            'completion_domain': 'serial-worker',
            'scratch_content': 'produced-by-each-replay',
            'output_content_lifetime': 'until-next-worker-execution',
            'address_lifetime': 'all-bucket-graphs'})
        resources.handle('graph:shared-memory', self, owner='graph-memory', pointers={})

    def borrow_output(self, output, graph):
        import torch
        if not output.is_contiguous():
            raise ValueError('shared graph output must be contiguous')
        # Release the allocator's output block after SAVE, while the graph keeps
        # the pool alive. Later captures may reuse it; sampling consumes logits
        # before the worker accepts another execution. No extra device copy.
        raw = torch.as_tensor(_BorrowedCUDAStorage(output, graph), device=output.device)
        return raw.view(output.dtype).view(output.shape)
