"""Experiment-only CPU placement observation for each actual prefill RPC."""
import ctypes
import os
from greedy_profile import Profile as BaseProfile


class Profile(BaseProfile):
    def __init__(self,prefill,graphs,rank,collective):
        assignment = os.environ.get('PREFILL_PROBE_CPUS')
        if assignment:
            os.sched_setaffinity(0,{int(assignment.split(',')[rank])})
        super().__init__(prefill,graphs,rank,collective)
        getcpu = ctypes.CDLL(None).sched_getcpu
        getcpu.restype = ctypes.c_int
        original = prefill.batch

        def batch(*args,**kwargs):
            cpu = getcpu()
            result = original(*args,**kwargs)
            if self.active:
                self.rows[-1].update(cpu_start=cpu,cpu_end=getcpu())
            return result
        prefill.batch = batch
