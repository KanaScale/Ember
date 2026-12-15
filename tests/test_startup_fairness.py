import unittest

from experiments.startup_fairness import gpu_times, record, summarize


class FairStartup(unittest.TestCase):
    def test_same_worker_pids_only(self):
        def sample(t, a, b):
            return dict(perf_ns=t*10**9, devices={'4':dict(compute_pids=a),'5':dict(compute_pids=b)})
        rows=[sample(1,[7],[]),sample(2,[8],[]),sample(3,[8],[9]),sample(8,[],[])]
        stats=gpu_times(rows,0,4*10**9)
        self.assertEqual((stats['first_gpu'],stats['all_gpu']),(2,3))

    def test_coalesced_updates(self):
        ticks=[]
        for total in (1,1,3,3):
            record(ticks,total)
        self.assertEqual(len(ticks),3)
        self.assertEqual(ticks[1],ticks[2])

    def test_window_excludes_warmup(self):
        rows=[]
        for i,n in enumerate([32]*5+[1024]*2):
            sent=10**9*(i+1)
            ticks=[sent+j*10**6 for j in range(1,n+1)]
            rows.append(dict(index=i,sent=sent,done=ticks[-1],times=ticks,token_ids=[0]*n))
        r=summarize(rows,0,10**9,1)
        self.assertEqual(r['done'],1.032)
        self.assertEqual(r['steady_tokens'],1024)
        self.assertEqual(r['begin'],6*10**9)
        rows[-1]['times'].pop()
        with self.assertRaises(AssertionError):
            summarize(rows,0,10**9,1)
