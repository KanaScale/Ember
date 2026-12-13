"""Check logical-to-physical page metadata without requiring a GPU."""

import unittest

from ember.execution.prefill_attention import chunk_page_metadata


class ChunkPageMetadataTests(unittest.TestCase):
    def test_partial_chunk_across_nonadjacent_pages(self):
        blocks = (7, 2, 9)
        slots = tuple(blocks[position // 4] * 4 + position % 4 for position in range(10))
        self.assertEqual(
            chunk_page_metadata(slots[:6], slots[6:], blocks, 4),
            ((0, 4), (0, 3), (7, 2, 9), (2,)),
        )

    def test_rejects_page_table_mismatch(self):
        with self.assertRaisesRegex(ValueError, "page table"):
            chunk_page_metadata((20, 21), (24,), (5, 8), 4)

    def test_full_last_page_reports_page_size(self):
        self.assertEqual(
            chunk_page_metadata((), (12, 13, 14, 15), (3,), 4),
            ((0, 4), (0, 1), (3,), (4,)),
        )


if __name__ == "__main__":
    unittest.main()
