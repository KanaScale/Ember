"""Persist FlashInfer SM90 CuTe expert specializations used by paged prefill."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path


def prepare_moe_modules():
    """Use the installed SM90 operator and norm without unrelated FlashInfer backends."""
    import importlib.util
    import sys
    if 'flashinfer' in sys.modules or version('flashinfer-python') != '0.7.4':
        return
    from ember.models.exact_cute_norm import _package
    root = Path(importlib.util.find_spec('flashinfer').origin).parent
    _package('flashinfer', root)
    _package('flashinfer.fused_moe', root / 'fused_moe')
    _package('flashinfer.fused_moe.cute_dsl', root / 'fused_moe/cute_dsl')
    from flashinfer.fused_moe.cute_dsl.sm90_fused_moe import cute_dsl_fused_moe_bf16
    sys.modules['flashinfer'].cute_dsl_fused_moe_bf16 = cute_dsl_fused_moe_bf16


def _bind_routing_module(utils, module):
    """Seed FlashInfer 0.7.4's original process-local LRU on the startup thread."""
    from types import SimpleNamespace
    get = utils._get_moe_utils_module
    if get.cache_info().currsize:
        raise RuntimeError('MoE routing module already initialized before LOAD')
    factory = utils.gen_moe_utils_module
    try:
        # Only substitute the verified binary while populating the existing
        # cache. No header scan, JIT spec generation or patch at request time.
        utils.gen_moe_utils_module = lambda: SimpleNamespace(build_and_load=lambda: module)
        if get() is not module:
            raise RuntimeError('failed to bind the archived MoE routing library')
    finally:
        utils.gen_moe_utils_module = factory


def ep_prefill_artifacts(archive, model, *, saving):
    """Bind the same eager operators that SAVE exercised outside decode graphs."""
    from flashinfer.fused_moe.cute_dsl import moe_utils
    from ember.execution.flashinfer_aot import stage_libraries
    from ember.models.exact_cute_norm import prefill_norm_artifacts

    if (version('flashinfer-python') != '0.7.4' or model.prepared_norm.contract['backend'] != 'cute-dsl'
            or not getattr(model, 'ep_execution_contract', None)):
        raise ValueError('EP prefill AOT requires FlashInfer 0.7.4 and the CuTe residual backbone')
    libraries = stage_libraries(archive, saving=saving, operator='moe_utils')
    prefill_norm_artifacts(model, archive, saving=saving, rms_only=True)
    if not saving:
        import tvm_ffi
        binary = archive / 'flashinfer-aot' / 'moe_utils' / 'moe_utils.so'
        _bind_routing_module(moe_utils, tvm_ffi.load_module(str(binary)))
    return libraries


def moe_artifacts(archive, *, saving):
    import torch
    import cutlass
    from cutlass.runtime import load_module
    from flashinfer.fused_moe.cute_dsl import (
        sm90_contiguous_gather_grouped_gemm_act_fusion as gather,
        sm90_contiguous_grouped_gemm_finalize_fusion as finalize,
    )
    if torch.cuda.get_device_capability() != (9, 0):
        raise ValueError('MoE prefill objects require SM90')
    caches = {'gather': gather._gather_kernel_cache, 'finalize': finalize._finalize_kernel_cache}
    contract = dict(version=1, cutlass=cutlass.__version__, flashinfer=version('flashinfer-python'),
                    sources=[sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (gather, finalize)])
    manifest = archive / 'moe-prefill.json'
    if saving:
        entries = []
        for kind, cache in caches.items():
            if not cache:
                raise ValueError(f'no warmed {kind} kernel to export')
            for key, kernel in cache.items():
                if key[:2] != (cutlass.BFloat16, cutlass.BFloat16):
                    raise ValueError('only BF16 MoE specializations can be archived')
                symbol = f'ember_{kind}_{len(entries)}'
                kernel.export_to_c(str(archive), symbol)
                obj = archive / (symbol + '.o')
                entries.append([kind, key[2:], sha256(obj.read_bytes()).hexdigest()])
        manifest.write_text(json.dumps(dict(contract=contract, entries=entries)))
    else:
        record = json.loads(manifest.read_text())
        if record['contract'] != contract:
            raise ValueError('incompatible MoE prefill backend')
        entries = record['entries']
        for i, (kind, args, digest) in enumerate(entries):
            cache = caches[kind]
            symbol = f'ember_{kind}_{i}'
            obj = archive / (symbol + '.o')
            if sha256(obj.read_bytes()).hexdigest() != digest:
                raise ValueError('MoE prefill object checksum differs from SAVE')
            # Token count, pointers and stream are dynamic arguments. Only
            # the two tile shapes in the static key require tuple restoration.
            key = (cutlass.BFloat16, cutlass.BFloat16, tuple(args[0]), tuple(args[1]), *args[2:])
            cache[key] = getattr(load_module(str(obj)), symbol)
    return len(entries)
