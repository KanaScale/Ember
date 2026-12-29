"""Load the installed TP bindings without FlashInfer's package barrels."""
import hashlib
import importlib
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import sys
import json
from copy import copy
from functools import cache
from types import ModuleType

import torch


def _package(name, path):
    module = ModuleType(name)
    module.__file__ = str(path / '__init__.py')
    module.__path__ = [str(path)]
    module.__package__ = name
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None,
        origin=module.__file__, is_package=True)
    module.__spec__.submodule_search_locations = module.__path__
    sys.modules[name] = module
    if '.' in name:
        setattr(sys.modules[name.rpartition('.')[0]], name.rpartition('.')[-1], module)


@cache
def _prepare_packages():
    if 'flashinfer' in sys.modules:
        raise RuntimeError('direct TP bindings must be prepared before FlashInfer imports')
    root = Path(importlib.util.find_spec('flashinfer').origin).parent
    for name, path in (
        ('flashinfer', root),
        ('flashinfer.norm', root / 'norm'),
        ('flashinfer.norm.kernels', root / 'norm' / 'kernels'),
        ('flashinfer.cute_dsl', root / 'cute_dsl'),
    ):
        _package(name, path)
    return root


@cache
def prepare_exact_cute():
    root = _prepare_packages()
    rms = importlib.import_module('flashinfer.norm.kernels.rmsnorm')
    fused = importlib.import_module('flashinfer.norm.kernels.fused_add_rmsnorm')
    return root, rms, fused


def preload_tp_backend(*, communication=True, dense=True):
    """Import the SM90 host bindings without probing CUDA on the default device."""
    if dense:
        prepare_exact_cute()
    else:
        _prepare_packages()
    # The exact norm contract or the archived operator plan specifies SM90.
    # Device capability is checked when binding on the selected rank.
    infer_arch = 'FLASHINFER_CUDA_ARCH_LIST' not in os.environ
    if infer_arch:
        os.environ['FLASHINFER_CUDA_ARCH_LIST'] = '9.0a'
    try:
        if communication:
            import flashinfer.comm
        if dense:
            from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
    finally:
        if infer_arch:
            del os.environ['FLASHINFER_CUDA_ARCH_LIST']


def bind_exact_cute(device):
    if os.environ.get('FLASHINFER_USE_CUDA_NORM') == '1':
        raise RuntimeError('exact CuTe norm requires CuTe backend selection')
    device = torch.device(device)
    capability = torch.cuda.get_device_capability(device)
    if capability != (9, 0):
        raise RuntimeError('exact CuTe norm is qualified only for H20')
    root, rms, fused = prepare_exact_cute()
    from flashinfer.utils import device_support_pdl
    pdl = device_support_pdl(device)
    contract = {'version': 2, 'backend': 'cute-dsl', 'enable_pdl': pdl,
        'device_capability': list(capability),
        'norm_source_sha256': hashlib.sha256((root / 'norm' / '__init__.py').read_bytes()).hexdigest(),
        'rmsnorm_source_sha256': hashlib.sha256(Path(rms.__file__).read_bytes()).hexdigest(),
        'fused_add_source_sha256': hashlib.sha256(Path(fused.__file__).read_bytes()).hexdigest(),
        'binding': 'direct-installed-cute-functions-v1',
        'selection_lifetime': 'worker', 'input_layout': '2d', 'weight_bias': 0.0}
    run = lambda out, x, w, eps: rms.rmsnorm_cute(x, w, out, eps,
        weight_bias=0.0, enable_pdl=pdl)
    add = lambda x, r, w, eps: fused.fused_add_rmsnorm_cute(x, r, w, eps,
        weight_bias=0.0, enable_pdl=pdl)
    return run, add, contract


def prefill_norm_artifacts(model, archive, *, saving, rms_only=False, all_hidden=False):
    """Export symbolic-row CuTe norms. EP uses Ember's residual kernel."""
    import cutlass
    import tvm_ffi

    norm = model.prepared_norm
    width = model.config.hidden_size
    contract = dict(format='ember-cute-prefill-v1', width=width, dtype='bfloat16',
                    norm=norm.contract, cutlass=cutlass.__version__, tvm_ffi=tvm_ffi.__version__)
    manifest = archive / 'prefill-norm.json'
    rms_path, add_path = archive / 'prefill-rms.o', archive / 'prefill-add.o'
    paths = (rms_path,) if rms_only else (rms_path, add_path)
    if all_hidden:
        if not rms_only or norm.contract.get('binding')!='direct-installed-cute-functions-v1':
            raise ValueError('standalone hidden norm requires the direct CuTe backend')
        contract['format'] = 'ember-cute-all-hidden-rms-v1'
    elif rms_only:
        contract['format'] = 'ember-cute-prefill-rms-v1'
    if saving:
        from flashinfer.norm.kernels import rmsnorm, fused_add_rmsnorm
        # Same cache keys as the FlashInfer wrappers used by the SAVE forward.
        args = (rmsnorm._torch_dtype_to_str(torch.bfloat16), width, 0.0,
                norm.contract['enable_pdl'], rmsnorm.get_sm_version())
        rms = rmsnorm._get_compiled_rmsnorm_kernel(*args, contiguous=True)
        rms.export_to_c(str(rms_path), 'ember_rms')
        if not rms_only:
            add = fused_add_rmsnorm._get_compiled_fused_add_rmsnorm_kernel(*args, contiguous=True)
            add.export_to_c(str(add_path), 'ember_add')
    contract['sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in paths}
    if saving:
        manifest.write_text(json.dumps(contract))
        return
    if json.loads(manifest.read_text()) != contract:
        raise ValueError('incompatible prefill norm objects; create a new SAVE')
    from cutlass.runtime import load_module
    rms = load_module(str(rms_path), enable_tvm_ffi=True).ember_rms
    if all_hidden:
        # All consumers of this PreparedNorm share width, type and row-major layout.
        norm.run = lambda out,x,w,eps: rms(x,w,out,x.shape[0],eps)
        return
    # Only the first input norm consumes a standalone hidden-width matrix.
    # Q/K norms retain the original width-128 dispatch. The residual path
    # always consumes contiguous hidden-width matrices in ResidualBackbone.
    first = copy(norm)
    first.run = lambda out, x, w, eps: rms(x, w, out, x.shape[0], eps)
    if not rms_only:
        add = load_module(str(add_path), enable_tvm_ffi=True).ember_add
        norm.add = first.add = lambda x, r, w, eps: add(x, r, w, x.shape[0], eps)
    target = model.first_norm if getattr(model, 'from_image', False) else model.model.layers[0].input_layernorm
    target.prepared = first
