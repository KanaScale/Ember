"""Compile per-role, per-operator and phased imports for the P0 TP4 device arm."""
from pathlib import Path
import os
import sys
import time

from experiments import sglang_import_plan as p0

port, bench = p0.port, p0.bench
ROOT = p0.PLAN.parent / 'full-v6'
RUNS = ROOT / 'gpu'
SOURCE = Path('/data/nvme2/kanascale/vendor/sglang-upstream-3e966530/python')
REGISTRY = Path('sglang/srt/layers/quantization/__init__.py')
PROFILES = {'p0': (), 'full': ('roles', 'ops', 'phases', 'catalog'),
            'no_roles': ('ops','phases','catalog'), 'no_phases': ('roles','ops','catalog'),
            'no_ops': ('roles','phases')}
WATCH = ('sglang.srt.managers.scheduler', 'sglang.srt.managers.tokenizer_manager',
         'sglang.srt.managers.detokenizer_manager', 'sglang.srt.model_executor.model_runner',
         'flashinfer', 'flashinfer.decode', 'flashinfer.prefill', 'flashinfer.fused_moe',
         'flashinfer.gemm', 'flashinfer.cute_dsl.blockscaled_gemm', 'sgplan_quant',
         'sglang.srt.layers.attention.flashinfer_backend')

# These entrypoints stay importable by name under multiprocessing spawn. Only
# their owner needs the corresponding implementation and its module side effects.
def run_scheduler_process(*args, **kwargs):
    from sglang.srt.managers.scheduler import run_scheduler_process as fn
    return fn(*args, **kwargs)


def run_detokenizer_process(*args, **kwargs):
    from sglang.srt.managers.detokenizer_manager import run_detokenizer_process as fn
    record('detokenizer', 'owner_loaded')
    return fn(*args, **kwargs)


def run_expert_backup_manager(*args, **kwargs):
    from sglang.srt.elastic_ep.expert_backup_manager import run_expert_backup_manager as fn
    return fn(*args, **kwargs)


def run_data_parallel_controller_process(*args, **kwargs):
    from sglang.srt.managers.data_parallel_controller import run_data_parallel_controller_process as fn
    return fn(*args, **kwargs)


def run_scheduler_process_with_init_pipe(*args, **kwargs):
    from sglang.srt.managers.data_parallel_controller import run_scheduler_process_with_init_pipe as fn
    return fn(*args, **kwargs)


def record(role, stage, **kw):
    import json
    point = dict(stage=stage, at=time.perf_counter(), count=len(sys.modules),
                 loaded=[m for m in WATCH if m in sys.modules], **kw)
    if 'SG_PORT_RUN' in os.environ:
        f = Path(os.environ['SG_PORT_RUN']) / f'phase-{role}.jsonl'
        with f.open('a') as out:
            print(json.dumps(point), file=out)
    else:
        print(role, point)


def during_dma():
    import importlib
    import torch
    import sgplan_roles
    rank = torch.cuda.current_device()
    record(rank, 'after_submit')
    for name in sgplan_roles.dma:
        importlib.import_module(name)
    record(rank, 'before_model_return')


def at_graphs():
    import torch
    import flashinfer
    # Resolve planned symbols once before capture/restore. Never insert proxies
    # into the attention execution path or into graph parameters.
    import sgplan_roles
    for symbol in sgplan_roles.attention:
        getattr(flashinfer, symbol)
    record(torch.cuda.current_device(), 'before_restore')


def replace(src, old, new):
    if src.count(old)!=1:
        raise ValueError(old)
    return src.replace(old,new)


def apply_port(rel):
    path = SOURCE / rel
    sha, changes = port.PATCHES[rel]
    assert port.digest(path)==sha
    src = path.read_text()
    for a,b in changes:
        src = replace(src,a,b)
    return src


def controller(src, roles, phases):
    if roles:
        for module, name in [('elastic_ep.expert_backup_manager','run_expert_backup_manager'),
                             ('managers.scheduler','run_scheduler_process'),
                             ('managers.detokenizer_manager','run_detokenizer_process')]:
            src=replace(src,f'from sglang.srt.{module} import {name}',
                        f'from experiments.sglang_import_stages import {name}')
        src=replace(src,'from sglang.srt.managers.data_parallel_controller import (',
                    'from sgplan_roles import (')
    if phases:
        src=replace(src, '''from sglang.srt.managers.tokenizer_manager import (
    TokenizerManager,
    get_tokenizer_worker_class,
)''','')
        src=replace(src,'from sglang.srt.parser.template_manager import TemplateManager','')
        token_import = '''        global TokenizerManager, get_tokenizer_worker_class, TemplateManager
        from sglang.srt.parser.template_manager import TemplateManager
        from sglang.srt.managers.tokenizer_manager import TokenizerManager, get_tokenizer_worker_class
        record('engine', 'tokenizer_bound')
'''
    else:
        token_import = ''
    anchor='        scheduler_init_result, scheduler_procs = cls._launch_scheduler_processes('
    src=replace(src,anchor,'''        from experiments.sglang_import_stages import record
        record('engine','dispatch')
'''+anchor)
    anchor='        scheduler_init_result.engine_info_bootstrap_server = ('
    return replace(src,anchor,token_import+anchor)


QUANT = '''"""BF16 does not need the full quantizer catalog. Preserve lookup on demand."""
from .base_config import QuantizationConfig

def get_quantization_config(quantization):
    from sgplan_quant import get_quantization_config as resolve
    return resolve(quantization)

def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    import sgplan_quant
    obj = getattr(sgplan_quant, name)
    globals()[name] = obj
    return obj
'''

# Only re-exports become lazy. Keep version, registration, JIT setup, logging,
# optional package gates and import-time checks in their original locations.
def operator_index(path, top):
    import ast
    src = path.read_text()
    tree=ast.parse(src)
    lines=src.splitlines(keepends=True)
    lazy={}
    for parent in tree.body:
        if isinstance(parent,ast.ImportFrom):
            candidates=[parent]
        elif isinstance(parent,ast.With) and top:
            candidates=parent.body
        elif not top and isinstance(parent,ast.If):
            candidates=parent.body
        else:
            continue
        for node in candidates:
            if not isinstance(node,ast.ImportFrom) or not node.level:
                continue
            if node.module in ('version','availability','tllm_enums','fi_trace') or (top and node.module=='utils'):
                continue
            if not node.module and any(a.name=='jit' for a in node.names):
                continue
            for a in node.names:
                module='.'*node.level+(node.module or a.name)
                lazy[a.asname or a.name]=(module,a.name if node.module else None)
            lines[node.lineno-1]=' '*node.col_offset+'pass\n' if node.col_offset else '\n'
            for i in range(node.lineno, node.end_lineno):
                lines[i]='\n'
    src=''.join(lines)
    assert lazy
    if top:
        # Reuse the upstream public symbol resolver and cache.
        src=replace(src,'def __getattr__(name: str):',
                    f'_LAZY_EXPORTS.update({lazy!r})\n\ndef __getattr__(name: str):')
    else:
        src += '\n_planned = '+repr(lazy)+'''
def __getattr__(name):
    if name not in _planned:
        raise AttributeError(name)
    import importlib
    mod, sym = _planned[name]
    value = getattr(importlib.import_module(mod, __name__), sym)
    globals()[name] = value
    return value
'''
    compile(src,str(path),'exec')
    return src, lazy


def flashinfer(root, site):
    files, tables = [], {}
    for pkg in ['flashinfer','flashinfer/cute_dsl']:
        src=site/pkg
        dest=root/pkg
        dest.mkdir()
        for path in src.iterdir():
            if pkg=='flashinfer/cute_dsl' and path.name=='availability.py':
                continue
            if path.name in ('__init__.py','__pycache__') or (pkg=='flashinfer' and path.name=='cute_dsl'):
                continue
            (dest/path.name).symlink_to(path)
        text, tables[pkg]=operator_index(src/'__init__.py',pkg=='flashinfer')
        (dest/'__init__.py').write_text(text)
        files += [src/'__init__.py',dest/'__init__.py']
    return files,tables


def lazy_modelopt(text):
    """Load FP4/FP8 classes only inside quantization functions referencing them."""
    import ast
    root = ast.parse(text)
    imp, = [n for n in root.body if isinstance(n,ast.ImportFrom)
            and n.module=='sglang.srt.layers.quantization.modelopt_quant']
    names = {a.asname or a.name for a in imp.names}
    lines = text.splitlines(keepends=True)
    stmt = '    from '+imp.module+' import '+', '.join(sorted(names))+'\n'
    for n in root.body:
        if not any(isinstance(x,ast.Name) and x.id in names for x in ast.walk(n)):
            continue
        assert isinstance(n,ast.FunctionDef), n.lineno
        i = n.body[1 if ast.get_docstring(n) else 0].lineno-1
        lines[i]=stmt+lines[i]
    lines[imp.lineno-1:imp.end_lineno]=[]
    return ''.join(lines)



def defer_optional(text, flag):
    """Keep the original try/except intact, binding its symbols at first use."""
    import ast
    import textwrap
    mod = ast.parse(text)
    probe, = [n for n in mod.body if isinstance(n,ast.Try) and
              any(isinstance(x,ast.Name) and x.id==flag for x in ast.walk(n))]
    names={a.asname or a.name for n in probe.body if isinstance(n,ast.ImportFrom)
           for a in n.names} | {flag}
    source=text.splitlines(keepends=True)
    first=probe.lineno-1
    moved=''.join(source[first:probe.end_lineno])
    loader=('from functools import lru_cache as _plan_cache\n'
            '@_plan_cache(maxsize=1)\ndef _bind_optional():\n'
            '    global '+', '.join(sorted(names))+'\n'+textwrap.indent(moved,'    '))
    touched=0
    for n in ast.walk(mod):
        if not isinstance(n,ast.FunctionDef):
            continue
        if not any(isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load)
                   and x.id in names for line in n.body for x in ast.walk(line)):
            continue
        i=n.body[1 if ast.get_docstring(n) else 0].lineno-1
        source[i]=' '*(n.col_offset+4)+'_bind_optional()\n'+source[i]
        touched+=1
    assert touched
    loader += f"""
def __getattr__(name):
    if name in {tuple(sorted(names))!r}:
        _bind_optional()
        if name in globals():
            return globals()[name]
    raise AttributeError(name)
"""
    source[first:probe.end_lineno]=[loader]
    return ''.join(source)



def defer_sm90(text):
    # Ask for the actual FP8 symbol only when selecting that backend.
    start=text.index('_HAS_FLASHINFER_SM90_SWAPAB = False')
    end=text.index('# H20 is Hopper',start)
    body='''from functools import lru_cache as _plan_cache
@_plan_cache(maxsize=1)
def _sm90_swapab():
    if get_platform().is_sm90 and is_flashinfer_available():
        try:
            from flashinfer.gemm import fp8_blockscale_gemm_sm90
            return True
        except ImportError:
            pass
    return False


'''
    text=text[:start]+body+text[end:]
    text=text.replace('_HAS_FLASHINFER_SM90_SWAPAB','_sm90_swapab()')
    anchor='    output = fp8_blockscale_gemm_sm90('
    return replace(text,anchor,'    from flashinfer.gemm import fp8_blockscale_gemm_sm90\n'+anchor)


def lazy_vision(srcs):
    # Qwen3 text uses get_text_tokenizer. Retain the compatibility hooks for
    # first image processor use without importing image code on this path.
    import ast
    rel=port.PREFIX/'utils/hf_transformers_patches.py'
    old='    _patch_image_processor_kwargs()\n    _patch_image_process_cuda_tensor()'
    text=replace((SOURCE/rel).read_text(),old,'')
    srcs[rel]=text+'\nfrom functools import lru_cache as _cache_image\n@_cache_image(maxsize=1)\ndef _plan_images():\n'+old+'\n'
    rel=port.PREFIX/'hf_transformers/processor.py'
    text=(SOURCE/rel).read_text()
    tree=ast.parse(text)
    lines=text.splitlines(keepends=True)
    for n in tree.body:
        if not isinstance(n,ast.FunctionDef):
            continue
        uses={a.id for a in ast.walk(n) if isinstance(a,ast.Name) and isinstance(a.ctx,ast.Load)}
        names=sorted(uses & {'AutoProcessor','AutoImageProcessor'})
        if names:
            i=n.body[1 if ast.get_docstring(n) else 0].lineno-1
            lines[i]=('    from sglang.srt.utils.hf_transformers_patches import _plan_images\n'
                      '    _plan_images()\n    from transformers import '+', '.join(names)+'\n'+lines[i])
    srcs[rel]=replace(''.join(lines),'    AutoImageProcessor,\n    AutoProcessor,\n','')


def cute_probe(site,layer):
    # PathFinder can check the nested package on disk without executing
    # cutlass/__init__.py. Check this private environment against normal lookup.
    from importlib import util, machinery
    root=util.find_spec('cutlass')
    target=machinery.PathFinder.find_spec('cutlass.cute',root.submodule_search_locations)
    assert target.origin==util.find_spec('cutlass.cute').origin
    rel=Path('flashinfer/cute_dsl/availability.py')
    src=(site/rel).read_text()
    src=replace(src,'and importlib.util.find_spec("cutlass.cute") is not None',
                'and importlib.machinery.PathFinder.find_spec("cutlass.cute", '
                'importlib.util.find_spec("cutlass").submodule_search_locations) is not None')
    compile(src,str(rel),'exec')
    assert not (layer/rel).exists()
    (layer/rel).write_text(src)
    return [site/rel,layer/rel]

def build(name):
    roles, ops, phases = [x in PROFILES[name] for x in ('roles','ops','phases')]
    root=ROOT/name
    p0.validate()
    root.mkdir(parents=True)
    port.OUT=root
    trigger = '        from experiments.sglang_import_stages import '
    srcs={rel:apply_port(rel) for rel in port.PATCHES}
    srcs[port.ENGINE]=controller(srcs[port.ENGINE],roles,phases)
    anchor="        mark('model')"
    srcs[port.SCHEDULER]=replace(srcs[port.SCHEDULER],anchor,anchor+'''
        from experiments.sglang_import_plan import proof
        proof()''')
    if phases:
        a='                indexed_load(self, model, model_config, target_device)'
        srcs[port.LOADER]=replace(srcs[port.LOADER],a,a+'''
                from experiments.sglang_import_stages import during_dma
                during_dma()''')
        a="        mark('graphs')"
        srcs[port.SCHEDULER]=replace(srcs[port.SCHEDULER],a,trigger+'at_graphs\n        at_graphs()\n'+a)
    if ops:
        srcs[REGISTRY]=QUANT
        weights=port.PREFIX/'model_loader/weight_utils.py'
        srcs[weights]=lazy_modelopt((SOURCE/weights).read_text())
        for path, flag in [('layers/moe/token_dispatcher/flashinfer.py', 'use_flashinfer'),
                           ('layers/quantization/modelopt_quant.py', 'enable_flashinfer_fp4_gemm')]:
            rel=port.PREFIX/path
            srcs[rel]=defer_optional((SOURCE/rel).read_text(),flag)
        scheme=port.PREFIX/'layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py'
        scheme_src=replace((SOURCE/scheme).read_text(),'    enable_flashinfer_fp4_gemm,\n','')
        srcs[scheme]=replace(scheme_src,'        if enable_flashinfer_fp4_gemm:',
            '        from sglang.srt.layers.quantization.modelopt_quant import enable_flashinfer_fp4_gemm\n'
            '        if enable_flashinfer_fp4_gemm:')
        fp8=port.PREFIX/'layers/quantization/fp8_utils.py'
        statement='from flashinfer import bmm_fp8 as _raw_flashinfer_bmm_fp8'
        text=replace((SOURCE/fp8).read_text(), '    '+statement+'\n','')
        anchor='        return _raw_flashinfer_bmm_fp8('
        srcs[fp8]=replace(text,anchor,'        '+statement+'\n'+anchor)
        srcs[fp8]=defer_sm90(srcs[fp8])
        lazy_vision(srcs)
        # A BF16 configuration still enumerates all quantizers at validation
        # time. Keep both validations, including the original override order.
        if 'catalog' in PROFILES[name]:
            config=port.PREFIX/'configs/model_config.py'
            statement='from sglang.srt.layers.quantization import QUANTIZATION_METHODS'
            text=replace((SOURCE/config).read_text(),
                         '        '+statement+'\n\n        supported_quantization = [*QUANTIZATION_METHODS]\n','')
            anchor='                    for _, method in QUANTIZATION_METHODS.items():'
            text=replace(text,anchor,'                    '+statement+'\n'+anchor)
            anchor='            if self.quantization not in supported_quantization:'
            srcs[config]=replace(text,anchor,'            '+statement+
                                 '\n            supported_quantization = [*QUANTIZATION_METHODS]\n'+anchor)
    originals=port.PATCHES
    port.PATCHES={rel:(port.digest(SOURCE/rel),[((SOURCE/rel).read_text(),text)]) for rel,text in srcs.items()}
    try:
        layer=port.overlay(SOURCE)
    finally:
        port.PATCHES=originals
    files=[p/rel for p in [SOURCE,layer] for rel in srcs]
    for f in ['transformers',p0.PKG]:
        (layer/f).symlink_to(p0.PLAN/f)
    tables={}
    if ops:
        (layer/'sgplan_quant.py').symlink_to(SOURCE/REGISTRY)
        site=Path(sys.executable).parents[1]/'lib/python3.12/site-packages'
        add,tables=flashinfer(layer,site)
        files+=add+cute_probe(site,layer)
    dp=SOURCE/'sglang/srt/managers/data_parallel_controller.py'
    assert 'SCHEDULER_PIDS_ARG = "scheduler_pids"' in dp.read_text()
    dma=['sglang.srt.layers.attention.flashinfer_backend','flashinfer.sampling',
         'sglang.srt.model_executor.model_runner_components.cuda_graph_setup']
    symbols=['BatchDecodeWithPagedKVCacheWrapper','BatchPrefillWithPagedKVCacheWrapper',
             'BatchPrefillWithRaggedKVCacheWrapper','fast_decode_plan']
    role=layer/'sgplan_roles.py'
    role.write_text('''from experiments.sglang_import_stages import (
    run_data_parallel_controller_process, run_scheduler_process_with_init_pipe)
SCHEDULER_PIDS_ARG = "scheduler_pids"
'''+f'dma = {dma!r}\nattention = {symbols!r}\n')
    meta=dict(active=PROFILES[name],dma=dma if phases else [],attention=symbols,
              operator_exports={k:len(v) for k,v in tables.items()},
              sha256={str(p):port.digest(p) for p in files+[role,dp,Path(__file__).resolve(),p0.PLAN/'plan.json']})
    bench.write(root/'manifest.json',meta)
    print(name, meta['active'],meta['operator_exports'])


def validate(name):
    manifest=ROOT/name/'manifest.json'
    m=bench.read(manifest)
    assert m['active']==list(PROFILES[name])
    for f,digest in m['sha256'].items():
        if port.digest(Path(f))!=digest:
            raise ValueError('Rebuild import plan: '+f)
    return [Path(f) for f in m['sha256']]+[manifest]


def cpu(role):
    import torch
    if role=='engine':
        from sglang.srt.entrypoints.engine import Engine
        assert Engine.run_scheduler_process_func.__module__=='experiments.sglang_import_stages'
    elif role=='detok':
        from sglang.srt.managers.detokenizer_manager import run_detokenizer_process as target
    else:
        from sglang.srt.managers.scheduler import run_scheduler_process as target
        record(role,'scheduler')
        print(p0.selection())
        during = __import__('sgplan_roles')
        import importlib
        for module in during.dma:
            importlib.import_module(module)
        import flashinfer
        for symbol in during.attention:
            assert getattr(flashinfer, symbol).__module__.startswith('flashinfer.')
    record(role,'ok')
    assert not torch.cuda.is_initialized()


if __name__=='__main__':
    command,*args=sys.argv[1:]
    if command=='build':
        for profile in args:
            build(profile)
    elif command=='cpu':
        cpu(*args)
    elif command=='run':
        lease,name,tag=args
        p0.OUT=RUNS
        p0.run(lease,'plan',tag,layer=ROOT/name/'overlay',extra=validate(name))
    else:
        raise SystemExit('build p0 full | cpu ROLE | run LEASE PROFILE TAG')
