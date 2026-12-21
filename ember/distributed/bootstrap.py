"""Start the primary context before importing the serving worker or PyTorch."""
import ctypes as ct
import os
import sys


class Primary:
    def __init__(self, rank, library):
        self.rank = rank
        self.lib = lib = ct.CDLL(library)
        lib.ember_primary_start.argtypes = [ct.c_int]
        lib.ember_primary_start.restype = ct.c_void_p
        lib.ember_primary_ready.argtypes = [ct.c_void_p]
        lib.ember_primary_wait.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double)]
        lib.ember_primary_close.argtypes = [ct.c_void_p]
        lib.ember_primary_close.restype = None
        self.handle = lib.ember_primary_start(rank)
        if not self.handle:
            raise RuntimeError('native primary context thread did not start')
        self.state = {'primary': self}

    def numa_node(self):
        from .worker_affinity import gpu_node
        buf = ct.create_string_buffer(32)
        code = self.lib.cuDeviceGetPCIBusId(buf, len(buf), self.rank)
        if code:
            raise RuntimeError(f'native PCI lookup failed: {code}')
        return gpu_node(buf.value.decode('ascii'))

    def is_alive(self):
        return not self.lib.ember_primary_ready(self.handle)

    def join(self):
        if 'finished' not in self.state:
            marks = (ct.c_double * 2)()
            error = self.lib.ember_primary_wait(self.handle, marks)
            self.state.update(started=marks[0], finished=marks[1])
            if error:
                self.state['error'] = RuntimeError(f'native primary context failed: {error}')

    def close(self):
        self.lib.ember_primary_close(self.handle)
        self.handle = None


if __name__ == '__main__':
    rank = int(sys.argv[sys.argv.index('--rank') + 1])
    inherited = None
    if mask := os.environ.pop('EMBER_RANK_START_CPUS', None):
        inherited = os.sched_getaffinity(0)
        os.sched_setaffinity(0, set(map(int, mask.split(','))) & inherited)
    primary = Primary(rank, os.environ['EMBER_WEIGHT_TRANSFER_LIBRARY'])
    primary.state['inherited_cpus'] = inherited
    try:
        from .worker import main
        main(early_cuda=(primary, primary.state))
    finally:
        primary.close()
