"""CPU-only C++ host preflight; file reads here supply offline test fixtures."""
import ctypes
import _ctypes
import gc
import hashlib
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from tests import test_current_v2_sections as producer_fixture


ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / 'experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-v2-source'
ORACLE = ROOT / 'experiments/results/h20-2026-11-30-s1-single-bucket-oracle/graph_63_FULL_t1_r1_UX_pcN.cugraph'


class SectionView(ctypes.Structure):
    _fields_ = [('data', ctypes.POINTER(ctypes.c_uint8)), ('size', ctypes.c_size_t)]


def hashes_from_nodes(image):
    count = struct.unpack_from('<I', image, 16)[0]
    table = struct.unpack_from('<Q', image, 64 + 24 + 8)[0]
    return tuple(struct.unpack_from('<Q', image, table + i * 168 + 36)[0]
                 if image[table + i * 168 + 4] == 0 else 0
                 for i in range(count))


class CurrentV2NativeHostPreflightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which('g++'):
            raise unittest.SkipTest('MinGW g++ unavailable')
        cls.assert_header_identity()
        cls.temp = tempfile.TemporaryDirectory()
        cls.dll = Path(cls.temp.name) / 'current_v2_preflight.dll'
        subprocess.run([
            'g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-shared', '-static',
            '-DEMBER_CURRENT_V2_PREFLIGHT_TESTING',
            '-o', str(cls.dll), str(ROOT / 'experiments/current_v2_native_host_preflight.cpp'),
            '-I' + str(HEADER),
        ], check=True, capture_output=True, text=True)
        cls.native = ctypes.CDLL(str(cls.dll))
        cls.check = cls.native.ember_validate_current_v2_image
        cls.check.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                              ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
                              ctypes.c_void_p, ctypes.c_size_t]
        cls.check.restype = ctypes.c_int
        cls.check_sections = cls.native.ember_validate_current_v2_sections
        cls.check_sections.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                                       ctypes.POINTER(SectionView), ctypes.c_size_t,
                                       ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t,
                                       ctypes.c_void_p, ctypes.c_size_t]
        cls.check_sections.restype = ctypes.c_int
        cls.owned_create = cls.native.ember_test_current_v2_owned_create
        cls.owned_create.argtypes = cls.check.argtypes
        cls.owned_create.restype = ctypes.c_void_p
        cls.owned_probe = cls.native.ember_test_current_v2_owned_probe
        cls.owned_probe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
                                    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8)]
        cls.owned_probe.restype = ctypes.c_int
        cls.owned_destroy = cls.native.ember_test_current_v2_owned_destroy
        cls.owned_destroy.argtypes = [ctypes.c_void_p]
        cls.owned_destroy.restype = None
        cls.owned_move = cls.native.ember_test_current_v2_owned_move
        cls.owned_move.argtypes = [ctypes.c_void_p]
        cls.owned_move.restype = ctypes.c_void_p

    @staticmethod
    def assert_header_identity():
        actual = hashlib.sha256((HEADER / 'BinaryGraphFormat.h').read_bytes()).hexdigest()
        if actual != 'ce44b14b66d9d12d44be5d3c7aa9f96a083ef856a92aa717405f86450a65c341':
            raise AssertionError('qualified Foundry v2 header identity changed')

    @classmethod
    def tearDownClass(cls):
        # Windows holds loaded DLLs open; release before deleting the fixture.
        _ctypes.FreeLibrary(cls.native._handle)
        cls.native._handle = 0
        cls.check = None
        cls.check_sections = None
        cls.owned_create = None
        cls.owned_probe = None
        cls.owned_destroy = None
        cls.owned_move = None
        cls.native = None
        cls.temp.cleanup()

    def setUp(self):
        fixture = producer_fixture.CurrentV2SectionsTest('test_eleven_sections_round_trip_without_archive_inputs')
        fixture.setUp()
        try:
            made = fixture.plan.produce()
            self.current = made.to_binary_for_cpu_test()
            self.header = made.header
            self.sections = made.sections
        finally:
            fixture.tearDown()

    def validate(self, image, hashes=None):
        if hashes is None:
            hashes = hashes_from_nodes(image)
        data = (ctypes.c_uint8 * len(image)).from_buffer_copy(image)
        hash_data = (ctypes.c_uint64 * len(hashes))(*hashes)
        error = ctypes.create_string_buffer(256)
        ok = self.check(data, len(image), hash_data, len(hashes), error, len(error))
        return ok == 1, error.value.decode()

    def assert_rejected(self, image, hashes=None, message=None):
        ok, reason = self.validate(image, hashes)
        self.assertFalse(ok, 'C++ accepted malformed input')
        if message:
            self.assertIn(message, reason)

    def test_current_producer_memory_image(self):
        self.assertEqual(self.validate(self.current), (True, ''))

    def test_current_memset_and_invalid_geometry(self):
        image = bytearray(self.current)
        table = struct.unpack_from('<Q', image, 64 + 24 + 8)[0]
        node = table + 168
        image[node + 4] = 1
        image[node + 8:node + 168] = bytes(160)
        struct.pack_into('<QI4xQQI4xQ', image, node + 8,
                         0x200004, 1, 1, 0, 0, 4)
        self.assertEqual(self.validate(image), (True, ''))
        for offset, fmt, value in ((16, '<I', 3), (24, '<Q', 0),
                                   (48, '<Q', 0), (20, '<I', 1)):
            bad = bytearray(image)
            struct.pack_into(fmt, bad, node + offset, value)
            self.assert_rejected(bad, message='memset')
        bad = bytearray(image)
        struct.pack_into('<Q', bad, node + 24, 2)
        self.assert_rejected(bad, message='memset pitch/span')

    def test_owned_copy_survives_input_mutation_and_release(self):
        image = (ctypes.c_uint8 * len(self.current)).from_buffer_copy(self.current)
        hashes = hashes_from_nodes(self.current)
        rank_hashes = (ctypes.c_uint64 * len(hashes))(*hashes)
        error = ctypes.create_string_buffer(256)
        handle = self.owned_create(image, len(image), rank_hashes, len(hashes),
                                   error, len(error))
        self.assertTrue(handle, error.value)
        try:
            def probe():
                node_id = ctypes.c_uint32()
                crc = ctypes.c_uint64()
                symbol_byte = ctypes.c_uint8()
                self.assertEqual(self.owned_probe(handle, ctypes.byref(node_id),
                                                   ctypes.byref(crc), ctypes.byref(symbol_byte)), 1)
                return node_id.value, crc.value, symbol_byte.value

            expected = probe()
            self.assertEqual(expected[1], hashes[0])
            original_handle = handle
            handle = self.owned_move(handle)
            self.assertTrue(handle)
            self.assertNotEqual(handle, original_handle)
            self.assertEqual(probe(), expected)
            for index in range(len(image)):
                image[index] = 0
            for index in range(len(rank_hashes)):
                rank_hashes[index] = 0
            del image, rank_hashes
            gc.collect()
            self.assertEqual(probe(), expected)
        finally:
            self.owned_destroy(handle)

    def test_public_handle_cannot_be_forged_or_mutated(self):
        include = '#include "current_v2_native_host_preflight.h"\n#include <utility>\n'
        types = include + '#include <type_traits>\n' + '''
using H = ember::ValidatedCurrentV2Graph;
static_assert(!std::is_default_constructible_v<H>);
static_assert(!std::is_constructible_v<H, foundry::BinaryGraphFile&&, size_t>);
static_assert(!std::is_constructible_v<H, foundry::BinaryGraphFile&&>);
static_assert(!std::is_copy_constructible_v<H>);
static_assert(!std::is_copy_assignable_v<H>);
static_assert(std::is_move_constructible_v<H>);
static_assert(std::is_move_assignable_v<H>);
int main() { return 0; }
'''
        self.assertEqual(self.compile_snippet(types).returncode, 0)
        for source in (
            include + 'int main() { ember::ValidatedCurrentV2Graph h; }\n',
            include + 'int main() { foundry::BinaryGraphFile f; ember::ValidatedCurrentV2Graph h(std::move(f), 1); }\n',
            include + 'void consume(ember::ValidatedCurrentV2Graph); int main() { foundry::BinaryGraphFile f; consume(std::move(f)); }\n',
            include + 'void mutate(ember::ValidatedCurrentV2Graph& h) { h.file_.sections = nullptr; }\n',
            include + 'void mutate(ember::ValidatedCurrentV2Graph& h) { h.file_.rank_binary_hashes = nullptr; }\n',
            include + 'void mutate(ember::ValidatedCurrentV2Graph& h) { h.file_.direct_views[0] = nullptr; }\n',
            include + 'void mutate(ember::ValidatedCurrentV2Graph& h) { h.file.sections = nullptr; }\n',
        ):
            with self.subTest(source=source.splitlines()[-1]):
                self.assertNotEqual(self.compile_snippet(source).returncode, 0)

    @staticmethod
    def compile_snippet(source):
        return subprocess.run([
            'g++', '-std=c++17', '-Wall', '-Wextra', '-fsyntax-only',
            '-I' + str(ROOT / 'experiments'), '-I' + str(HEADER), '-x', 'c++', '-'
        ], input=source, capture_output=True, text=True)

    def test_production_binary_has_no_test_escape_symbols(self):
        binary = Path(self.temp.name) / 'production_preflight.dll'
        subprocess.run([
            'g++', '-std=c++17', '-Wall', '-Wextra', '-shared', '-static',
            '-o', str(binary), str(ROOT / 'experiments/current_v2_native_host_preflight.cpp'),
            '-I' + str(HEADER),
        ], check=True, capture_output=True, text=True)
        symbols = subprocess.run(['nm', '-g', str(binary)], check=True,
                                 capture_output=True, text=True).stdout
        self.assertNotIn('ember_test_current_v2_owned_', symbols)
        self.assertNotIn('ember_validate_current_v2_image', symbols)

    def test_direct_eleven_section_views_and_missing_view(self):
        header = (ctypes.c_uint8 * len(self.header)).from_buffer_copy(self.header)
        blobs = [(ctypes.c_uint8 * len(part)).from_buffer_copy(part) for part in self.sections]
        views = (SectionView * 11)(*(SectionView(blob, len(blob)) for blob in blobs))
        hashes = hashes_from_nodes(self.current)
        hash_data = (ctypes.c_uint64 * len(hashes))(*hashes)
        error = ctypes.create_string_buffer(256)
        self.assertEqual(self.check_sections(header, len(header), views, 11,
                                             hash_data, len(hashes), error, len(error)), 1, error.value)
        self.assertEqual(self.check_sections(header, len(header), views, 10,
                                             hash_data, len(hashes), error, len(error)), 0)
        self.assertIn(b'eleven', error.value)
        old = views[1].data
        views[1].data = None
        self.assertEqual(self.check_sections(header, len(header), views, 11,
                                             hash_data, len(hashes), error, len(error)), 0)
        self.assertIn(b'null nonempty', error.value)
        views[1].data = old

    def test_offline_rank0_oracle_is_v2_parseable(self):
        # The old rank archive is read only by this test, never by the C++ API.
        image = ORACLE.read_bytes()
        self.assertEqual(hashlib.sha256(image).hexdigest(),
                         '24faad855e88b3e85188fcf7e232a05704f156c034b2a0a14d167342110d08ef')
        self.assertEqual(struct.unpack_from('<I', image, 8)[0], 2)
        self.assertEqual(self.validate(image), (True, ''))

    def test_truncated_overlapping_wrong_version_and_directory(self):
        self.assert_rejected(self.current[:-1], message='range')
        overlap = bytearray(self.current)
        struct.pack_into('<Q', overlap, 64 + 2 * 24 + 8, 328)
        self.assert_rejected(overlap, message='overlap')
        version = bytearray(self.current)
        struct.pack_into('<I', version, 8, 1)
        self.assert_rejected(version, message='exact')
        version = bytearray(self.current)
        struct.pack_into('<I', version, 8, 3)
        self.assert_rejected(version, message='exact')
        missing = bytearray(self.current)
        struct.pack_into('<I', missing, 64 + 3 * 24, 99)
        self.assert_rejected(missing, message='section')

    def test_missing_wrong_hash_and_bad_pdl(self):
        hashes = hashes_from_nodes(self.current)
        self.assert_rejected(self.current, hashes[:-1], 'hash array')
        self.assert_rejected(self.current, (hashes[0] ^ 1,) + hashes[1:], 'hash/symbol')
        self.assert_rejected(self.current, (hashes[0], 1), 'non-kernel hash')
        edge = bytearray(self.current)
        edge_off = struct.unpack_from('<Q', edge, 64 + 2 * 24 + 8)[0]
        edge[edge_off + 8] = 2
        self.assert_rejected(edge, message='PDL')
        edge = bytearray(self.current)
        struct.pack_into('<I', edge, edge_off + 4, 9999)
        self.assert_rejected(edge, message='endpoint')

    def test_header_and_parameter_bounds(self):
        unknown = bytearray(self.current)
        struct.pack_into('<I', unknown, 12, 0x80000000)
        self.assert_rejected(unknown, message='header')
        reserved = bytearray(self.current)
        reserved[40] = 1
        self.assert_rejected(reserved, message='header')
        param = bytearray(self.current)
        param_off = struct.unpack_from('<Q', param, 64 + 3 * 24 + 8)[0]
        struct.pack_into('<I', param, param_off, 0xffffffff)
        self.assert_rejected(param, message='parameter span')

    def test_symbol_must_start_at_boundary_and_have_no_internal_nul(self):
        node_off = struct.unpack_from('<Q', self.current, 64 + 24 + 8)[0]
        after_start = bytearray(self.current)
        struct.pack_into('<II', after_start, node_off + 44, 1, 13)
        self.assert_rejected(after_start, message='hash/symbol')

        internal_nul = bytearray(self.current)
        strings_off = struct.unpack_from('<Q', internal_nul, 64 + 8)[0]
        internal_nul[strings_off + 3] = 0
        string_count = struct.unpack_from('<I', internal_nul, 32)[0]
        struct.pack_into('<I', internal_nul, 32, string_count + 1)
        self.assert_rejected(internal_nul, message='hash/symbol')

    def test_duplicate_dependency_rejected_by_cpp(self):
        header = bytearray(self.header)
        old_count = struct.unpack_from('<I', header, 20)[0]
        self.assertEqual(old_count, 1)
        struct.pack_into('<I', header, 20, 2)
        parts = list(self.sections)
        parts[2] = parts[2] * 2
        image = bytearray(header)
        image.extend(bytes(11 * 24))
        for index, part in enumerate(parts):
            struct.pack_into('<IIQQ', image, 64 + index * 24,
                             index, 0, len(image), len(part))
            image.extend(part)
            image.extend(bytes((-len(part)) % 8))
        self.assert_rejected(image, message='duplicate')


if __name__ == '__main__':
    unittest.main()
