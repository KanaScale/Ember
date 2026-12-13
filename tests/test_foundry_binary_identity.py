import hashlib
import unittest

from ember.bindings.foundry_binary_identity import foundry_crc64, identify_current_binary


class FoundryBinaryIdentityTests(unittest.TestCase):
    def test_crc64_xz_reference_and_same_byte_identities(self):
        # Standard CRC-64/XZ check vector, independent of the code's bit loop.
        current = b'123456789'
        self.assertEqual(foundry_crc64(current), 0x995DC9BBDF1939FA)
        expected_sha = hashlib.sha256(current).hexdigest()
        result = identify_current_binary(current, expected_sha256=expected_sha,
                                         expected_foundry_crc64=0x995DC9BBDF1939FA)
        self.assertEqual((result.sha256, result.foundry_crc64, result.nbytes),
                         (expected_sha, 0x995DC9BBDF1939FA, len(current)))

    def test_current_binary_mismatch_is_rejected(self):
        for kwargs in ({'expected_sha256': '0' * 64}, {'expected_foundry_crc64': 1}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, 'mismatch'):
                identify_current_binary(b'current cubin bytes', **kwargs)

    def test_missing_current_bytes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'current binary'):
            identify_current_binary(b'')

    def test_table_matches_original_bitwise_crc_across_lengths(self):
        def bitwise(data):
            value = (1 << 64) - 1
            for byte in data:
                value ^= byte
                for _ in range(8):
                    value = (value >> 1) ^ (0xC96C5795D7870F42 if value & 1 else 0)
            return value ^ ((1 << 64) - 1)
        import random
        rng = random.Random(20261202)
        for size in (1, 7, 8, 9, 255, 256, 257, 4096):
            data = rng.randbytes(size)
            with self.subTest(size=size):
                self.assertEqual(foundry_crc64(data), bitwise(data))
                self.assertEqual(foundry_crc64(bytes(bytearray(data))), bitwise(data))
                changed = data[:-1] + bytes([data[-1] ^ 1])
                self.assertEqual(foundry_crc64(changed), bitwise(changed))
                self.assertNotEqual(foundry_crc64(changed), foundry_crc64(data))


if __name__ == '__main__':
    unittest.main()
