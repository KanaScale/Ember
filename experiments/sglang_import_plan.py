"""Offline import plan for the SGLang + Foundry device arm, Qwen3-32B TP4.

Build and check under the SGLang interpreter with GPUs hidden. Use the normal
benchmark interpreter for LOAD. The original packages and SAVE are read-only.
"""
import json
import os
from pathlib import Path
import sys
import time

from experiments import sglang_port as port

bench = port.bench
OUT = bench.RUNS / 'sglang-import-20261216'
PLAN = OUT / 'plan'
OUT = OUT / 'gpu'
BASE = bench.RUNS / 'p02-20261212'
MODEL = BASE / 'Qwen3-32B'
ARCHIVE = BASE / 'archive-c2'
ARCH = 'Qwen3ForCausalLM'
PKG = 'sg_planned_model'
# HF also calls define_import_structure on individual model subdirectories.
# Keep these on the original path. Both global lookups share a read-only index.
BIND = '''    _key = os.path.realpath(module_path)
    if (_key, prefix) in _planned_roots:
        _plan_hits.add(prefix)
        return {k: v.copy() for k, v in _planned_roots[_key, prefix].items()}
'''
LOAD = '''import json as _json
import os as _os
with open(_os.path.join(_os.path.dirname(__file__), "index.json"), encoding="utf-8") as _f:
    _plan = _json.load(_f)
PACKAGE_DISTRIBUTION_MAPPING = _plan["packages"]
_plan_hits = set()
_root = _plan["models"]
_planned_roots = {}
for _prefix, _key in ((None, _os.path.join(_root, "__init__.py")), ("models", _root)):
    _planned_roots[_key, _prefix] = {
        frozenset(backends): {("models." if _prefix else "") + sub: set(names)
                              for sub, names in entries.items()}
        for backends, entries in _plan["exports"]
    }
del _plan
'''


def encode(structure):
    return [[sorted(key), {name: sorted(values) for name, values in group.items()}]
            for key, group in structure.items()]


def prepare():
    import transformers
    from transformers.utils import import_utils as hf

    src = Path(hf.__file__)
    tf = src.parents[1]
    models = tf / 'models'
    assert transformers.__version__ == '5.19.0'
    assert bench.read(MODEL / 'config.json')['architectures'] == [ARCH]
    assert bench.read(ARCHIVE / 'warmup_state.json')['memory_pool_config']['max_total_num_tokens'] == 163840
    raw = hf.define_import_structure(str(models / '__init__.py'))
    # transformers.__init__ augments the cached mapping with its own exports.
    pristine = hf.define_import_structure.__wrapped__(models, prefix='models')
    assert {k:{'models.'+m:v for m,v in d.items()} for k,d in raw.items()} == pristine
    data = dict(packages=hf.PACKAGE_DISTRIBUTION_MAPPING, models=str(models.resolve()), exports=encode(raw))
    body = src.read_text()
    for old, new in [('PACKAGE_DISTRIBUTION_MAPPING = importlib.metadata.packages_distributions()', LOAD),
                     ('    import_structure = create_import_structure_from_path(module_path)',
                      BIND.replace('os.path', '_os.path')+'    import_structure = create_import_structure_from_path(module_path)')]:
        assert body.count(old) == 1
        body = body.replace(old, new)
    compile(body, str(src), 'exec')
    PLAN.mkdir(parents=True)
    # Mirror only the path to import_utils. No installed package is rewritten.
    for path, skip in [(tf, 'utils'), (tf / 'utils', src.name)]:
        target = PLAN / path.relative_to(tf.parent)
        target.mkdir()
        for sibling in path.iterdir():
            if sibling.name not in (skip, '__pycache__'):
                (target / sibling.name).symlink_to(sibling)
    out = PLAN / 'transformers/utils'
    (out / src.name).write_text(body)
    bench.write(out / 'index.json', data)
    # Registry's external package first path defers the full architecture scan.
    # Use the upstream implementation, not a second copy of the model.
    (PLAN / PKG).mkdir()
    (PLAN / PKG / '__init__.py').write_text('')
    (PLAN / PKG / 'target.py').write_text('from sglang.srt.models.qwen3 import EntryClass\n')
    import sglang
    srt = Path(sglang.__file__).parent / 'srt'
    files = [src, tf/'__init__.py', tf/'models/__init__.py', srt/'models/registry.py', srt/'models/qwen3.py',
             MODEL/'config.json', ARCHIVE/'warmup_state.json', *artifacts()]
    meta = dict(version=1, python=sys.version, transformers=transformers.__version__, architecture=ARCH,
                packages=len(data['packages']), entries=sum(len(d) for d in raw.values()),
                sha256={str(f):port.digest(f) for f in files})
    bench.write(PLAN/'plan.json', meta)
    print('Offline index', meta['packages'], meta['entries'], sum(f.stat().st_size for f in artifacts()))


def artifacts():
    return [PLAN/'transformers/utils'/n for n in ('import_utils.py','index.json')] + [
        PLAN/PKG/n for n in ('__init__.py','target.py')]


def validate():
    meta = bench.read(PLAN/'plan.json')
    assert meta['architecture'] == ARCH and meta['version'] == 1
    for path, digest in meta['sha256'].items():
        if port.digest(Path(path)) != digest:
            raise ValueError('Stale plan: ' + path)
    return [Path(p) for p in meta['sha256']] + [PLAN/'plan.json']


def selection():
    import transformers.utils.import_utils as hf
    from sglang.srt.models.registry import ModelRegistry
    cls, arch = ModelRegistry.resolve_model_cls([ARCH])
    assert cls.__module__ == 'sglang.srt.models.qwen3' and arch == ARCH
    return dict(model=cls.__module__, default_scan=ModelRegistry._default_models_loaded,
                hf_hits=len(getattr(hf,'_plan_hits',())), modules=len(sys.modules),
                model_modules=sum(m.startswith('sglang.srt.models.') for m in sys.modules))


def proof():
    from experiments.sglang_port_workers import trace
    import torch
    trace(torch.cuda.current_device(), 'imports_bound', **selection())


def cpu_check():
    import importlib.metadata as md
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.managers.scheduler import run_scheduler_process
    import transformers.utils.import_utils as hf
    engine_end = time.perf_counter()
    result = selection()
    end = time.perf_counter()
    import torch
    assert not torch.cuda.is_initialized()
    if os.environ.get('SGLANG_EXTERNAL_MODEL_PACKAGE') == PKG:
        assert not result['default_scan'] and result['hf_hits']
        assert hf.PACKAGE_DISTRIBUTION_MAPPING == md.packages_distributions()
        for (path, prefix), value in hf._planned_roots.items():
            original = hf.spread_import_structure(hf.create_import_structure_from_path(path))
            if prefix:
                original = {k:{prefix+'.'+m:v for m,v in d.items()} for k,d in original.items()}
            assert value == original
    return result, engine_end, end


def run(lease, mode, name, *, layer=PLAN, extra=()):
    assert mode in ('base', 'plan')
    files = [*validate(), *extra]
    OUT.mkdir(exist_ok=True)
    port.OUT = OUT
    # Same measurement point in both arms, once per rank after model construction.
    patch = port.PATCHES[port.SCHEDULER][1]
    old, new = patch[0]
    patch[0] = (old, new.replace("mark('model')", """mark('model')
        from experiments.sglang_import_plan import proof
        proof()"""))
    with port.configured('device'):
        prepare_device = bench.prepare

        def prepare_run(folder, arm, claim):
            cmd, env, archive, sources, refs, spec = prepare_device(folder, arm, claim)
            assert archive == ARCHIVE and Path(spec['model']) == MODEL
            assert '--cuda-graph-persistence' in spec['args'] and 'load' in spec['args']
            receipt = bench.read(folder/'command.json')
            flags = receipt['env']
            assert env['CUDA_VISIBLE_DEVICES'] == '4,5,6,7'
            if mode == 'plan':
                flags.update(PYTHONPATH=str(layer)+os.pathsep+flags['PYTHONPATH'],
                             SGLANG_EXTERNAL_MODEL_PACKAGE=PKG)
                env.update(flags)
            receipt['import_plan'] = mode
            bench.write(folder/'command.json',receipt)
            sources.extend([Path(__file__).resolve(), *files])
            return cmd, env, archive, sources, refs, spec

        bench.prepare = prepare_run
        bench.run(name, 'C', lease)
    folder = OUT/name
    result = bench.read(folder/'summary.json')
    assert not result['mismatches'] and not result['text_misses']
    for rank in range(4):
        x, = [e for e in map(json.loads,(folder/f'rank{rank}.jsonl').read_text().splitlines())
              if e['event']=='imports_bound']
        assert bool(x['hf_hits']) == (mode=='plan') and x['default_scan'] == (mode=='base')
    print('Validated',name,x,flush=True)


if __name__ == '__main__':
    t = time.perf_counter()
    if sys.argv[1] == 'build':
        prepare()
        print('build seconds',time.perf_counter()-t)
    elif sys.argv[1] == 'cpu':
        result, engine_end, end = cpu_check()
        print(result, 'engine_s', engine_end-t, 'resolution_s',end-engine_end)
    elif sys.argv[1] == 'run':
        run(*sys.argv[2:])
    else:
        raise SystemExit('build | cpu | run LEASE base|plan NAME')
