"""Load the installed CuTe norm functions without FlashInfer's package barrels."""
import hashlib
import importlib
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import sys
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


def bind_exact_cute(device):
    if 'flashinfer' in sys.modules:
        raise RuntimeError('exact CuTe norm must bind before FlashInfer imports')
    if os.environ.get('FLASHINFER_USE_CUDA_NORM') == '1':
        raise RuntimeError('exact CuTe norm requires CuTe backend selection')
    device = torch.device(device)
    capability = torch.cuda.get_device_capability(device)
    if capability != (9, 0):
        raise RuntimeError('exact CuTe norm is qualified only for H20')
    root = Path(importlib.util.find_spec('flashinfer').origin).parent
    for name, path in (
        ('flashinfer', root),
        ('flashinfer.norm', root / 'norm'),
        ('flashinfer.norm.kernels', root / 'norm' / 'kernels'),
        ('flashinfer.cute_dsl', root / 'cute_dsl'),
    ):
        _package(name, path)
    rms = importlib.import_module('flashinfer.norm.kernels.rmsnorm')
    fused = importlib.import_module('flashinfer.norm.kernels.fused_add_rmsnorm')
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
