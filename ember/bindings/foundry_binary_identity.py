"""Identity of a *current* binary for the pinned Foundry module hook.

The fixed hook.cpp computes CRC-64/XZ over the binary bytes and uses that
uint64 with a symbol name to find a loaded CUDA function. SHA256 remains the
semantic registry's collision-resistant binary identity. This module only
checks bytes; it does not register or attest to a live CUDA module.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib


_POLY_REFLECTED = 0xC96C5795D7870F42
_MASK = (1 << 64) - 1


def _crc_table():
    table = []
    for byte in range(256):
        value = byte
        for _ in range(8):
            value = (value >> 1) ^ (_POLY_REFLECTED if value & 1 else 0)
        table.append(value)
    return tuple(table)


_TABLE = _crc_table()


@lru_cache(maxsize=32)
def _crc64_bytes(data: bytes) -> int:
    # Content-keyed immutable bytes: this caches only a checksum, never a module
    # handle or a claim that a function/owner is live in the current process.
    value = _MASK
    for byte in data:
        value = (value >> 8) ^ _TABLE[(value ^ byte) & 255]
    return value ^ _MASK


def foundry_crc64(data: bytes) -> int:
    """Match hook.cpp's boost::crc_optimal<64, ECMA, all-ones, all-ones, true, true>."""
    if not isinstance(data, bytes) or not data:
        raise ValueError('current binary bytes are required')
    return _crc64_bytes(data)


@dataclass(frozen=True)
class CurrentBinaryIdentity:
    sha256: str
    foundry_crc64: int
    nbytes: int


@lru_cache(maxsize=32)
def _identity_bytes(data: bytes) -> CurrentBinaryIdentity:
    return CurrentBinaryIdentity(hashlib.sha256(data).hexdigest(), foundry_crc64(data), len(data))


def identify_current_binary(data: bytes, *, expected_sha256: str | None = None,
                            expected_foundry_crc64: int | None = None) -> CurrentBinaryIdentity:
    """Reject any mismatch between expected identities and the same current bytes."""
    if not isinstance(data, bytes) or not data:
        raise ValueError('current binary bytes are required')
    result = _identity_bytes(data)
    crc, sha = result.foundry_crc64, result.sha256
    if expected_sha256 is not None and expected_sha256 != sha:
        raise ValueError('current binary SHA256 mismatch')
    if expected_foundry_crc64 is not None and expected_foundry_crc64 != crc:
        raise ValueError('current Foundry binary CRC64 mismatch')
    return result
