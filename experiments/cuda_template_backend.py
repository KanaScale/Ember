"""Small CUDA Driver adapter for the declared-ABI proof, not the model backend.

No capture API is used. Foundry integration remains a separate adapter task.
Unknown launch attributes / PDL edges are rejected rather than downgraded.
"""
import ctypes
import hashlib
from pathlib import Path


class Driver:
    def __init__(self, rank):
        from cuda.bindings import driver
        self.api = driver
        self.call('cuInit', 0)
        if self.call('cuDeviceGetCount') != 2:
            raise RuntimeError('proof requires exactly two visible allocated devices')
        self.device = self.call('cuDeviceGet', rank)
        self.context = self.call('cuDevicePrimaryCtxRetain', self.device)
        self.call('cuCtxSetCurrent', self.context)
        self.allocations, self.imports = [], []

    def call(self, name, *args):
        result = getattr(self.api, name)(*args)
        if int(result[0]) != 0:
            raise RuntimeError(f'{name}: {result[0]}')
        return result[1] if len(result) == 2 else result[1:]

    def allocate(self, size):
        pointer = self.call('cuMemAlloc', size)
        self.allocations.append(pointer)
        return pointer

    def export(self, pointer):
        handle = self.call('cuIpcGetMemHandle', pointer)
        return ctypes.string_at(handle.getPtr(), 64)

    def open(self, data):
        if len(data) != 64:
            raise ValueError('invalid CUDA IPC handle size')
        handle = self.api.CUipcMemHandle()
        ctypes.memmove(handle.getPtr(), data, 64)
        pointer = self.call('cuIpcOpenMemHandle', handle, 1)
        self.imports.append(pointer)
        return pointer

    def write(self, pointer, values):
        storage = (ctypes.c_float * len(values))(*values)
        self.call('cuMemcpyHtoD', pointer, ctypes.addressof(storage), ctypes.sizeof(storage))

    def read(self, pointer, count):
        storage = (ctypes.c_float * count)()
        self.call('cuMemcpyDtoH', ctypes.addressof(storage), pointer, ctypes.sizeof(storage))
        return list(storage)

    def close(self):
        # Called only after all ranks finished replay, or after group failure.
        for pointer in self.imports:
            self.call('cuIpcCloseMemHandle', pointer)
        for pointer in reversed(self.allocations):
            self.call('cuMemFree', pointer)
        self.call('cuDevicePrimaryCtxRelease', self.device)


class Executable:
    def __init__(self, driver, graph, binary):
        self.driver = driver
        self.graph = self.exec = self.module = None
        self.parameters = []
        sha = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
        if any(node.variant.binary_sha256 != sha for node in graph.nodes):
            raise ValueError('actual CUDA binary differs from declared variant')
        if any(n.node.attributes for n in graph.nodes) or any((e.from_port, e.to_port, e.type) != (0, 0, 0) for e in graph.edges):
            raise ValueError('proof backend does not support launch attributes or PDL edges')
        self.module = driver.call('cuModuleLoad', str(binary).encode())
        self.graph = driver.call('cuGraphCreate', 0)
        handles = {}
        try:
            for bound in graph.nodes:
                node = bound.node
                params = driver.api.CUDA_KERNEL_NODE_PARAMS()
                params.func = driver.call('cuModuleGetFunction', self.module, bound.variant.symbol.encode())
                params.gridDimX, params.gridDimY, params.gridDimZ = node.grid
                params.blockDimX, params.blockDimY, params.blockDimZ = node.block
                params.sharedMemBytes = node.shared_memory
                storage = [ctypes.create_string_buffer(argument, len(argument)) for argument in bound.arguments]
                pointers = (ctypes.c_void_p * len(storage))(*(ctypes.addressof(a) for a in storage))
                params.kernelParams = ctypes.addressof(pointers)
                self.parameters.append((params, storage, pointers))
                handles[node.id] = driver.call('cuGraphAddKernelNode', self.graph, None, 0, params)
            for edge in graph.edges:
                driver.call('cuGraphAddDependencies', self.graph, [handles[edge.source]], [handles[edge.target]], None, 1)
            self.exec = driver.call('cuGraphInstantiate', self.graph, 0)
        except BaseException:
            self.close()
            raise

    def launch(self):
        self.driver.call('cuGraphLaunch', self.exec, 0)
        self.driver.call('cuCtxSynchronize')

    def close(self):
        for name, handle in (('cuGraphExecDestroy', self.exec), ('cuGraphDestroy', self.graph),
                             ('cuModuleUnload', self.module)):
            if handle is not None:
                self.driver.call(name, handle)
        self.exec = self.graph = self.module = None
