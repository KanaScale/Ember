"""Opt-in fixed all64 source manifest, validated once per worker."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from contextvars import ContextVar

_current_sources = ContextVar('ember_current_sources', default=None)

MANIFEST_SHA256 = '92a1a3af17b70d3a7431ef8ddec5e6efe2bf0f66cc8d36cba59a85ae70a940c6'


@lru_cache(maxsize=1)
def _manifest(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError('unqualified all64 source manifest')
    return json.loads(raw)['graphs']


def qualification(index):
    path = os.environ.get('EMBER_CURRENT_SOURCE_MANIFEST')
    return _manifest(path)[str(index)] if path else None


def verify_source(index, path):
    q = qualification(index)
    if q is None: raise ValueError('all64 source manifest required')
    path = Path(path)
    snapshot = _current_sources.get()
    if snapshot is not None:
        snapshot.read(index, path)  # checked against this manifest before publication
        if snapshot.hashes[path.name] != q['files'][path.name]:
            raise ValueError('source snapshot qualification changed')
        return q
    if hashlib.sha256(path.read_bytes()).hexdigest() != q['files'][path.name]:
        raise ValueError(f'current source differs from qualified manifest: {path.name}')
    return q


def read_source(index, path):
    snapshot = _current_sources.get()
    return snapshot.read(index, path) if snapshot is not None else Path(path).read_bytes()


def prepared_operator_source(index):
    snapshot = _current_sources.get()
    if snapshot is None:
        return None
    if snapshot.index != index:
        raise ValueError('wrong graph source preparation context')
    return snapshot.operator_source
