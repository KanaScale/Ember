from dataclasses import replace
from struct import unpack_from
from types import SimpleNamespace
import unittest

from ember.execution.mixed_buckets import bucket, pack_plan, pack_pages, capture_layout, profitable_padding, TUNED
from ember.graphs.prefill_graphs import PrefillGraphs
from unittest.mock import patch
from ember.execution.prefill_attention import batch_page_metadata
from ember.distributed.config import ParallelConfig


class BucketTests(unittest.TestCase):
    def test_admission(self):
        c=ParallelConfig('model',world_size=4,mode='save',archive='/tmp/test',max_batch=64,max_context=4096,
            operator_resources=True,decode_fastpath=True,worker_prepare_overlap=True,
            prefill_graphs=True,prefill_decode_overlap=True,prefill_chunk_size=128,
            prefill_token_relay=True,mixed_forward=True,prefill_qkv_fusion=True,
            coalesce_prefill=True,coalesce_requests=16,mixed_backbone='buckets-v1')
        self.assertNotEqual(c.compatibility(),replace(c,mixed_backbone='62x32:fa2').compatibility())
        self.assertNotEqual(c.compatibility(),replace(c,mixed_backbone='buckets-v2').compatibility())
        packed=replace(c,mixed_backbone='buckets-v2',batch_token_budget=2048)
        for policy in ('pack','align','cohort'):
            self.assertEqual(packed.compatibility(),replace(packed,graph_schedule=policy).compatibility())
        with self.assertRaises(ValueError):replace(packed,batch_token_budget=1024,graph_schedule='cohort')
        for invalid in (c,replace(c,batch_token_budget=2048),replace(packed,batch_token_budget=0)):
            with self.assertRaises(ValueError):replace(invalid,graph_schedule='align')
        for changes in ({'block_size':8},{'prefill_qkv_fusion':False},{'coalesce_requests':4}):
            with self.assertRaises(ValueError):replace(c,**changes)

    def test_measured_routes(self):
        def step(n,c,time=8.,bad=0):
            return dict(backend='fa2',rows=n,cap=c,alternative=10.,body=time,bind_us=100,mismatches=bad)
        traces=[step(47,48),step(77,92),step(182,192,9.95),step(137,143,8.,1),
                step(377,392),step(437,452),step(467,497),step(482,497)]*2
        self.assertEqual(profitable_padding(traces+[step(107,128)]),{47:48,482:497})
        self.assertTrue({48,77,392,452,467}<=set(TUNED))

    def test_cost_lookup_preserves_layout_guard(self):
        entry=SimpleNamespace(layout=(0,0,0,16))
        attention=SimpleNamespace(wrapper=SimpleNamespace(_backend='fa2',_plan_info=[76,47,0,16]+[0]*10+[1]))
        g=SimpleNamespace(routes=[None]*498,mixed_pair=[SimpleNamespace(attention=attention)])
        g.routes[47]=entry
        with patch('ember.execution.mixed_buckets.prepare_plan',return_value=entry) as prepare:
            self.assertIs(PrefillGraphs.bind_mixed(g,0,47,32),entry)
            for n in (377,437,2048):
                self.assertIsNone(PrefillGraphs.bind_mixed(g,0,n,32))
            attention.wrapper._plan_info[3]=64
            self.assertIsNone(PrefillGraphs.bind_mixed(g,0,47,32))
            prepare.assert_called_once_with(attention,entry,32)

    def test_eager_split_tile_and_slack(self):
        p=[76,62,0,16]+[0]*10+[1]
        self.assertEqual(bucket(47,32,p),48)
        self.assertEqual(bucket(47,31,p),48)
        self.assertIsNone(bucket(47,33,p))
        self.assertIsNone(bucket(77,32,p))
        p[3]=64
        self.assertEqual(bucket(77,32,p),92)
        self.assertIsNone(bucket(65,32,p))
        self.assertEqual(bucket(257,32,p),257)
        p[3]=128
        self.assertEqual(bucket(497,32,p),497)
        self.assertIsNone(bucket(513,32,p))
        p[14]=0
        self.assertIsNone(bucket(497,32,p))

    def test_relocated_split_plan(self):
        src=bytes(range(256))*10
        dst=bytearray([255])*3300
        live=[68,77,0,64,0,272,544,960,816,948,0,0,0,0,1]
        template=[78,96,1120,128,0,320,640,1136,960,1092,0,0,1536,1,1]
        w=SimpleNamespace(_plan_info=template)
        fixed=capture_layout(w,96)
        self.assertEqual(fixed[3],64)
        pack_plan(src,live,dst,fixed)
        self.assertEqual(unpack_from('<I',dst,1120)[0],77)
        for k,n in ((4,68),(5,68),(6,68),(7,78),(8,33),(9,1)):
            self.assertEqual(src[live[k]:live[k]+n*4],dst[fixed[k]:fixed[k]+n*4])
        self.assertEqual(dst[1536:1614],bytes([1])*68+bytes(10))
        self.assertEqual(dst[1614],255)
        pack_plan(src,live,dst,fixed,29)
        self.assertEqual(dst[960+30*4:960+33*4],src[816+29*4:816+30*4]*3)

    def test_compact_packet_tail_on_a_shorter_batch(self):
        import numpy as np
        views=[np.full(n,-1,dtype=np.int32) for n in (33,33,32,64)]
        used=pack_pages(dict(qo=[0,1,6],kv=[0,2,3],last=[9,5],indices=[4,2,7]),views,2)
        self.assertEqual(used,33)
        self.assertEqual(views[0].tolist(),[0,1]+[6]*31)
        self.assertEqual(views[1].tolist(),[0,2]+list(range(3,34)))
        self.assertEqual(views[2].tolist(),[9,5]+[1]*30)
        self.assertEqual(views[3][:used].tolist(),[4,2,7]+[0]*30)

    def test_zero_query_descriptors_have_no_write_slots(self):
        chunks=(SimpleNamespace(start=16,token_ids=(7,)),SimpleNamespace(start=0,token_ids=(8,)*17))
        meta=batch_page_metadata(chunks,[(4,8),(7,11)],16,4)
        self.assertEqual(meta,((0,1,18,18,18),(0,2,4,5,6),(4,8,7,11,0,0),(1,1,1,1)))
