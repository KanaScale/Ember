import unittest
from benchmarks.memory import summarize_memory


class MemoryTests(unittest.TestCase):
    def test_window_excludes_startup_and_distinguishes_simultaneous_peak(self):
        def row(seconds, a, b):
            ns=seconds*1_000_000_000
            return {'perf_ns':ns,'query_begin_ns':ns-1,'query_end_ns':ns+1,
                    'devices':{'4':{'used_bytes':a},'5':{'used_bytes':b}}}
        rows=[row(5,9000,9000),row(10,100,300),row(11,200,100),
              row(12,100,300),row(13,50,50),row(15,60,60),row(16,9999,9999)]
        raw=[{'start_perf_ns':10_000_000_000,'responses':[{'perf_ns':12_000_000_000}]}]
        result=summarize_memory(rows,raw,row(0,10,10),row(4,80,80))
        self.assertEqual(result['per_gpu']['4']['request_peak_bytes'],200)
        self.assertEqual(result['request_peak_simultaneous_total_bytes'],400)
        self.assertEqual(result['per_gpu']['4']['after_1s_bytes'],50)
        self.assertEqual(result['per_gpu']['4']['after_3s_bytes'],60)
        with self.assertRaises(ValueError):
            summarize_memory(rows[:4],raw,row(0,10,10),row(4,80,80))


if __name__=='__main__':unittest.main()
