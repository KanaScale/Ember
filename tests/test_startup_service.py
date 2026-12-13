"""Startup service counts include wait, full completion, exact outputs and failures."""
import unittest

from experiments.arrival_rate import rescale, summarize
from experiments.service_curve import SECOND, analyze, classify


def request(i=0, start=0, first=2*SECOND):
    ticks = [start + first + j*30_000_000 for j in range(128)]
    return dict(id=i, arrival=start, input=128, sent=start+SECOND, first=ticks[0],
                done=ticks[-1]+1, tokens_ns=ticks, match=True)


class StartupService(unittest.TestCase):
    def test_replay_keeps_identity_and_scales_only_arrival(self):
        source = [dict(id=0, arrival=15, input=128), dict(id=1, arrival=90, input=512)]
        self.assertEqual(rescale(source,150),source)
        self.assertEqual(rescale(source,50),[dict(id=0,arrival=5,input=128), dict(id=1,arrival=30,input=512)])
        self.assertEqual(rescale(source,300)[1]['arrival'],180)
        self.assertEqual(source[0]['arrival'],15)

    def test_rate_window_separates_arrivals_from_emitted_tokens(self):
        rows = [request(i,start=t*SECOND) for i,t in enumerate((29,30,49,50,59))]
        data = summarize(rows,60)
        self.assertEqual(data['fixed']['n'],2)
        self.assertEqual(data['fixed']['strict_rps'],2/20)
        self.assertEqual(data['fixed']['output_tps'],256/20)
        self.assertEqual(data['fixed']['pending_at_end'],1)
        self.assertEqual(data['tail']['n'],3)
        self.assertGreater(data['drain_s'],0)

    def test_rate_late_start_includes_upstream_wait(self):
        row = request(start=SECOND, first=51*SECOND)
        row['sent'] = 51*SECOND
        data = summarize([row],60)
        self.assertIsNone(data['first_good'])
        self.assertEqual(data['total']['valid'],1)
        self.assertEqual(data['total']['strict'],0)
        self.assertEqual(data['fixed']['pending_at_end'],1)
        self.assertEqual(data['fixed']['output_tps'],0)

    def test_inclusive_thresholds_and_wait(self):
        r = request()
        self.assertTrue(classify(r)['strict'])
        self.assertFalse(classify(request(first=2*SECOND+1))['basic'])
        r['tokens_ns'][-1] += 1
        self.assertFalse(classify(r)['basic'])

    def test_strict_gap_and_mismatch(self):
        r = request()
        for j in range(1, 128):
            r['tokens_ns'][j] = r['first']+100_000_000+(j-1)*10_000_000
        self.assertTrue(classify(r)['strict'])
        r['tokens_ns'][1] += 1
        self.assertFalse(classify(r)['strict'])
        self.assertTrue(classify(r)['basic'])
        r['match'] = False
        self.assertFalse(classify(r)['basic'])

    def test_arrival_cohort_and_completion_cutoff(self):
        r = request(start=149*SECOND)
        error = dict(id=1, input=512, arrival=0, sent=10*SECOND, done=11*SECOND, error='503')
        x = analyze([r,error])
        self.assertEqual(x['checkpoints']['150']['pending'],1)
        self.assertEqual(x['checkpoints']['150']['basic'],0)
        self.assertEqual(x['total']['failed'],1)
        self.assertEqual(x['late']['basic_rps'],1/60)
        self.assertEqual(x['late']['mean_inflight'],0)
        self.assertGreater(x['drain_s'],0)
