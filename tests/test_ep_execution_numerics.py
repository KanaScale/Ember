"""Run explicitly under a scheduler allocation with EMBER_GPU_TESTS=1."""
import os
import unittest
import torch


@unittest.skipUnless(os.environ.get('EMBER_GPU_TESTS') == '1', 'requires allocated SM90 GPU')
class EPExecutionNumerics(unittest.TestCase):
    @torch.inference_mode()
    def test_residual_rounding_and_cute_reduction(self):
        from ember.models.prepared_norm import PreparedNorm
        from ember.models.residual_norm import add_rmsnorm_bf16_residual
        torch.manual_seed(91)
        x = torch.randn(257, 2048, device='cuda', dtype=torch.bfloat16)
        residual = torch.randn_like(x)
        weight = torch.randn(2048, device='cuda', dtype=torch.bfloat16)
        expected_residual = x + residual
        expected = PreparedNorm('cuda').rmsnorm(expected_residual, weight, 1e-6)
        add_rmsnorm_bf16_residual(x, residual, weight, 1e-6)
        self.assertTrue(torch.equal(residual, expected_residual))
        self.assertTrue(torch.equal(x, expected))

    @torch.inference_mode()
    def test_small_experts_match_cute_for_dense_and_empty_routes(self):
        from ember.models.small_moe import small_experts
        from flashinfer import cute_dsl_fused_moe_bf16
        torch.manual_seed(97)
        x = torch.randn(4, 2048, device='cuda', dtype=torch.bfloat16)
        w1 = torch.randn(32, 1536, 2048, device='cuda', dtype=torch.bfloat16) * .02
        w2 = torch.randn(32, 2048, 768, device='cuda', dtype=torch.bfloat16) * .02
        scores = torch.softmax(torch.randn(4, 8, device='cuda'), -1)
        cases = [torch.arange(32, device='cuda').reshape(4, 8),
                 torch.arange(8, device='cuda').expand(4, 8).contiguous(),
                 torch.arange(32, device='cuda').reshape(4, 8) + 32]
        for ids in cases:
            ids = ids.int()
            expected = cute_dsl_fused_moe_bf16(
                x, ids, scores, w1, w2, num_experts=128, top_k=8,
                num_local_experts=32, local_expert_offset=0, use_fused_finalize=False,
                tactic=(64, ((64, 64), 1), ((64, 64), (1, 1), False)))
            actual = small_experts(x, ids, scores, w1, w2, 0)
            self.assertTrue(torch.equal(expected, actual))

    @torch.inference_mode()
    def test_routing_preserves_full_softmax_and_ties(self):
        from ember.models.moe_route import route_top8
        torch.manual_seed(31)
        logits = torch.cat((
            torch.randn(4096, 128, device='cuda', dtype=torch.bfloat16),
            torch.zeros(4, 128, device='cuda', dtype=torch.bfloat16),
            torch.randint(-2, 3, (32, 128), device='cuda').bfloat16()))
        expected, ids = torch.softmax(logits.float(), -1).topk(8, dim=-1)
        expected = expected / expected.sum(-1, keepdim=True)
        actual, actual_ids = route_top8(logits, from_logits=True)
        self.assertTrue(torch.equal(ids.int(), actual_ids))
        self.assertTrue(torch.equal(expected, actual))

    @torch.inference_mode()
    def test_qkv_long_positions_and_strided_storage(self):
        from ember.models.prepared_norm import PreparedNorm
        from ember.models.prefill_prepare import prepare_prefill
        from flashinfer.rope import apply_rope_pos_ids
        torch.manual_seed(93)
        rows, hq, hk, dim = 33, 32, 4, 128
        qkv = torch.randn(rows, (hq + 2 * hk) * dim, device='cuda', dtype=torch.bfloat16)
        qw = torch.randn(dim, device='cuda', dtype=torch.bfloat16)
        kw = torch.randn_like(qw)
        pos = torch.arange(rows, device='cuda') * 127
        pos[-1] = 4095
        slots = torch.arange(rows, device='cuda') * 7 % 64
        storage = torch.empty(64, 2, 3, hk, dim, device='cuda', dtype=torch.bfloat16)
        key, value = storage[:, 0, 1], storage[:, 1, 1]
        q, k, v = qkv.split([hq * dim, hk * dim, hk * dim], -1)
        norm = PreparedNorm('cuda')
        q = norm.rmsnorm(q.reshape(-1, dim), qw, 1e-6).reshape(rows, hq, dim)
        k = norm.rmsnorm(k.reshape(-1, dim), kw, 1e-6).reshape(rows, hk, dim)
        q, k = apply_rope_pos_ids(q, k, pos, interleave=False, rope_theta=1000000.)
        actual = prepare_prefill(qkv, qw, kw, pos, slots, key, value,
                                 hq, hk, dim, 1e-6, 1000000., exact_cute=True)
        self.assertTrue(torch.equal(actual, q))
        self.assertTrue(torch.equal(key[slots], k))
        self.assertTrue(torch.equal(value[slots], v.reshape(rows, hk, dim)))


if __name__ == '__main__':
    unittest.main()
