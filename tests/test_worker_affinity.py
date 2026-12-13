import unittest
from ember.distributed.worker_affinity import select_worker_cpus
from ember.distributed.config import ParallelConfig


class WorkerAffinityTests(unittest.TestCase):
    def test_smt_siblings_are_not_assigned_to_different_ranks(self):
        topology=[(cpu,0,0,cpu//2) for cpu in range(16)]
        self.assertEqual(select_worker_cpus([0]*4,topology),(0,4,8,12))

    def test_numa_and_caller_cpuset_are_respected(self):
        topology=[(cpu,cpu//8,cpu//8,cpu//2) for cpu in range(16) if cpu%2]
        result=select_worker_cpus([1,0,1,0],topology)
        self.assertEqual(result,(9,1,13,5))
        self.assertEqual(len(set(cpu//2 for cpu in result)),4)

    def test_fallback_uses_distinct_allowed_cores(self):
        topology=[(cpu,1,1,cpu//2) for cpu in (9,11,13,15)]
        result=select_worker_cpus([0,0,1,1],topology)
        self.assertEqual(len(set(result)),4)
        self.assertEqual(set(result),{9,11,13,15})

    def test_insufficient_physical_cores_preserves_inherited_mask(self):
        self.assertEqual(select_worker_cpus([0]*4,[(cpu,0,0,cpu//2) for cpu in range(4)]),(None,)*4)

    def test_host_placement_is_not_a_gpu_archive_identity(self):
        self.assertEqual(ParallelConfig('model',worker_cpu_affinity=True).compatibility(),
                         ParallelConfig('model',worker_cpu_affinity=False).compatibility())


if __name__=='__main__':unittest.main()
