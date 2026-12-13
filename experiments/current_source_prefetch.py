"""Bounded CPU source preparation overlapping rank-local CUDA lowering.

Only representative structure and semantic recipes cross the thread boundary.
No current tensor, CUDA handle, communicator or allocation state is inspected.
Prepared Python descriptions transfer to one consumer; bytes are immutable.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from types import MappingProxyType
import atexit

from experiments.current_graph_sources import qualification, _current_sources


@dataclass(frozen=True)
class PreparedSources:
    index: int
    root: Path
    files: object
    hashes: object
    structure: object
    operator_source: object
    seconds: float
    operand_program: object = None

    def read(self, index, path):
        path = Path(path)
        if index != self.index or path.resolve().parent != self.root:
            raise ValueError('source snapshot graph or directory mismatch')
        try:
            return self.files[path.name]
        except KeyError:
            raise ValueError(f'file outside qualified source snapshot: {path.name}') from None


def _prepare(root, index, hashes, graph_sha, structural_sha, node_count, operator_count):
    # Imports are pure CPU. No torch/Foundry context is created on this thread.
    from ember.research.representative_graph_source import read_representative_graph
    from experiments.graph63_current_operator_lowering import prepare_current_source_coverage

    started = time.monotonic()
    files = {}
    for name, expected in hashes.items():
        path = root / name
        if Path(name).name != name or path.resolve().parent != root:
            raise ValueError('source manifest must contain local file names')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'current source differs from qualified manifest: {name}')
        files[name] = data
    batch = 64 - index
    name = f'graph_{index}_FULL_t{batch}_r{batch}_UX_pcN.cugraph'
    structure = read_representative_graph(root / name, representative_rank=0,
                                         source_bytes=files[name])
    if (structure.source_sha256 != graph_sha or len(structure.nodes) != node_count
            or structure.structural_sha256 != structural_sha):
        raise ValueError('prefetched representative structure differs from manifest')
    operator_name = f'ember-gemm-calls-{index}.json'
    prepared = prepare_current_source_coverage(
        files[operator_name], files[f'semantic-recipe-{index}.json'],
        graph_index=index, graph_nodes=node_count, operator_nodes=operator_count,
        qualified_operator_sha256=hashes[operator_name])
    operand_program = None
    import os
    if os.environ.get('EMBER_CURRENT_OPERAND_PREFETCH') == '1':
        from experiments.current_operand_prefetch import compile_operand_program
        from ember.research.graph63_activation_layout import LAYOUT_SHA256
        from ember.resources.mapped_ranges import MappedRangeIndex
        import json
        layout = Path(os.environ['EMBER_GRAPH63_SHARED_LAYOUT']).read_bytes()
        if hashlib.sha256(layout).hexdigest() != LAYOUT_SHA256:
            raise ValueError('operand source preparation requires the qualified layout')
        operand_program = compile_operand_program(prepared, MappedRangeIndex(json.loads(layout)['live_ranges']))
    return PreparedSources(index, root, MappingProxyType(files),
                           MappingProxyType(hashes), structure, prepared,
                           time.monotonic() - started, operand_program)


class CurrentSourcePrefetch:
    """One producer and bounded lookahead; default retains current/next only."""
    def __init__(self, root, indices, *, background=True, ahead=1):
        self.root = Path(root).resolve(strict=True)
        self.indices = tuple(indices)
        if (not self.indices or len(set(self.indices)) != len(self.indices)
                or any(type(i) is not int or not 0 <= i < 64 for i in self.indices)):
            raise ValueError('invalid prefetch graph sequence')
        if type(ahead) is not int or not 1 <= ahead <= 64:
            raise ValueError('prefetch depth must be between 1 and 64')
        self.ahead = ahead
        # Authenticate and copy scalar metadata before launching the producer.
        self.specs = {}
        for i in self.indices:
            q = qualification(i)
            if q is None:
                raise ValueError('source prefetch requires a qualified manifest')
            self.specs[i] = (dict(q['files']), q['graph_sha256'],
                             q['structural_sha256'], q['nodes'],
                             q['counts']['operator'] + q['counts'].get('memset', 0))
        import os
        self.use_process = background and os.environ.get('EMBER_CURRENT_SOURCE_PROCESS') == '1'
        if self.use_process and ahead != len(self.indices):
            raise ValueError('CPU source process requires the full early-source window')
        self.process_worker = None
        self.executor = (ThreadPoolExecutor(max_workers=1, thread_name_prefix='ember-source')
                         if background and not self.use_process else None)
        self.pending = {}
        self.position = 0
        self.closed = False
        self.started = False
        self.active = False
        self.metrics = dict(mode='overlap' if background else 'serial', graphs=0,
                            source_bytes=0, producer_seconds=0., wait_seconds=0.,
                            prefetch_depth=ahead)
        self.metrics['backend'] = 'process' if self.use_process else 'thread' if background else 'serial'

    def _submit(self, index):
        if self.executor is not None and index not in self.pending:
            self.pending[index] = self.executor.submit(
                _prepare, self.root, index, *self.specs[index])

    def __enter__(self):
        if self.closed or self.started:
            raise ValueError('prefetch lifecycle already started or closed')
        self.started = True
        self.started_at = time.monotonic()
        if self.use_process:
            from experiments.current_source_process import SourceProcess
            self.process_worker = SourceProcess(self.root, self.indices, self.specs)
            self.pending.update(self.process_worker.futures)
        for index in self.indices[:self.ahead]:
            self._submit(index)
        return self

    @contextmanager
    def graph(self, index):
        if (self.closed or self.active or _current_sources.get() is not None
                or self.position >= len(self.indices) or index != self.indices[self.position]):
            raise ValueError('prefetch graphs must be consumed once in declared order')
        started = time.monotonic()
        if self.executor is None and self.process_worker is None:
            snapshot = _prepare(self.root, index, *self.specs[index])
        else:
            self._submit(index)
            snapshot = self.pending.pop(index).result()
            if self.process_worker is not None:
                self.process_worker.futures.pop(index, None)
        self.metrics['wait_seconds'] += time.monotonic() - started
        self.metrics['producer_seconds'] += snapshot.seconds
        self.metrics['source_bytes'] += sum(len(data) for data in snapshot.files.values())
        self.metrics['graphs'] += 1
        self.position += 1
        for future_index in self.indices[self.position:self.position + self.ahead]:
            self._submit(future_index)
        token = _current_sources.set(snapshot)
        self.active = True
        try:
            yield snapshot
        finally:
            self.active = False
            _current_sources.reset(token)

    def __exit__(self, *error):
        self.closed = True
        if self.process_worker is not None:
            self.process_worker.close()
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()


_early = None


def start_early_source_preparation():
    """Framework constructor hook, before weight loading; CPU sources only."""
    import os
    global _early
    if os.environ.get('EMBER_CURRENT_SOURCE_PREPARATION') != 'early':
        return
    if _early is not None:
        raise ValueError('early source preparation already owned by a model runner')
    indices = tuple(int(x) for x in os.environ['EMBER_CURRENT_GRAPH_INDICES'].split(','))
    _early = CurrentSourcePrefetch(os.environ['EMBER_GRAPH62_ASSETS'], indices,
                                   ahead=len(indices))
    _early.metrics['mode'] = 'early'
    _early.__enter__()


def take_early_source_preparation(root, indices):
    global _early
    if (_early is None or _early.root != Path(root).resolve()
            or _early.indices != tuple(indices)):
        raise ValueError('early source preparation needs the Framework startup hook')
    result, _early = _early, None
    result.metrics['framework_lead_seconds'] = time.monotonic() - result.started_at
    return result


def _close_unclaimed_early():
    global _early
    if _early is not None:
        _early.__exit__(None, None, None)
        _early = None


atexit.register(_close_unclaimed_early)
