import unittest
import torch
from ember.execution.greedy_output import local_candidate, select_candidates, output_contract
from ember.models.tp_fastpath import vocab_partition_width
from ember.distributed.config import ParallelConfig


class GreedyOutputTests(unittest.TestCase):
    def check(self, logits, world):
        vocab = logits.shape[-1]
        width = vocab_partition_width(vocab, world)
        # NaN padding must never become a valid candidate.
        padded = torch.full((logits.shape[0], world * width), float('nan'), dtype=logits.dtype)
        padded[:, :vocab] = logits
        candidates = torch.stack([local_candidate(padded[:, r*width:(r+1)*width], r*width, vocab)
                                  for r in range(world)])
        torch.testing.assert_close(select_candidates(candidates), logits.argmax(-1), rtol=0, atol=0)
        self.assertEqual(candidates.shape, (world, logits.shape[0], 4))

    def test_random_bf16_fp32_and_large_token_ids(self):
        torch.manual_seed(42)
        for dtype in (torch.bfloat16, torch.float32):
            for world, vocab in ((2, 53), (4, 19), (4, 70003)):
                logits = torch.randn(3, vocab, dtype=dtype)
                logits[0, -1] = 100
                self.check(logits, world)

    def test_ties_infinities_nans_and_empty_shards(self):
        for world in (2, 4):
            logits = torch.full((5, 19), -10.0)
            logits[0, [3, 10, 18]] = 5
            logits[1, :] = float('-inf')
            logits[2, [7, 15]] = float('inf')
            logits[3, [2, 9, 17]] = float('nan')
            logits[4, [8, 18]] = 0
            self.check(logits, world)
        self.check(torch.tensor([[0.0], [float('-inf')]]), 4)

    def test_contract_freezes_semantics_and_archive_changes(self):
        contract = output_contract(151936, 37984, 4)
        self.assertEqual(contract['result'], 'token_ids')
        self.assertEqual(contract['tie_break'], 'lowest-global-token-id')
        with self.assertRaises(ValueError): output_contract((1 << 24) + 1, 1, 4)
        self.assertEqual(ParallelConfig('model', decode_fastpath=True).compatibility()['model_execution'],
                         'dense-decoder-v5-prepared-norm')


if __name__ == '__main__': unittest.main()
