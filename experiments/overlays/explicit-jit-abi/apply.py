"""Patch an isolated pinned SGLang checkout with same-path JIT launch export."""
from pathlib import Path
import argparse
import hashlib


def replace_once(path, old, new):
    value = path.read_text()
    if value.count(old) != 1:
        raise ValueError(f'unqualified source anchor: {path}: {old[:70]}')
    path.write_text(value.replace(old, new, 1))


def apply(root):
    here = Path(__file__).resolve().parent
    base = root / 'python/sglang/kernels/jit'
    utils = base / 'include/sgl_kernel/utils.cuh'
    qknorm = base / 'csrc/elementwise/qknorm.cuh'
    norm = root / 'python/sglang/kernels/ops/layernorm/norm.py'
    originals = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (utils, qknorm, norm)}
    expected = (
        'a3544ef1c0f803d2da1c08cdbd946b18f465aa83ce534a7ecba08f2493c8d019',
        '629a8d158031f685fddf1da6977958b172e6ab8f72634ac30e31ea373bbbe74c',
        '69f1aa9fa8cf9cd085f68953ce39949e40dd213963fc25210a1a778b507b50fa',
    )
    if tuple(originals.values()) != expected:
        raise ValueError('pinned SGLang JIT source identity changed')
    replace_once(utils, '#include <optional>',
                 '#include <optional>\n#include <vector>\n#include <stdexcept>')
    replace_once(utils, 'struct LaunchKernel {',
                 (here / 'launch_sink.inc').read_text() + '\nstruct LaunchKernel {')
    target = '    RuntimeDeviceCheck(::cudaLaunchKernelEx(&m_config, kernel, std::forward<Args>(args)...), m_location);'
    replacement = '''    if (ember_launch_sink) {
      auto& sink = *ember_launch_sink;
      if (sink.function) throw std::runtime_error("multiple launches in one descriptor");
      cudaKernel_t function = nullptr;
      RuntimeDeviceCheck(::cudaGetKernel(&function, reinterpret_cast<const void*>(kernel)), m_location);
      sink.function = reinterpret_cast<uint64_t>(function);
      sink.config = m_config;
      sink.config.attrs = nullptr;
      sink.pdl = m_config.numAttrs && m_config.attrs[0].id == cudaLaunchAttributeProgrammaticStreamSerialization;
      auto append = [&](const auto& value) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
        sink.arguments.emplace_back(bytes, bytes + sizeof(value));
      };
      (append(args), ...);
      return;
    }
''' + target
    replace_once(utils, target, replacement)
    replace_once(qknorm, '#include <cstdint>',
                 '#include <cstdint>\n#include <array>\n#include <stdexcept>\n#include <tvm/ffi/container/array.h>')
    declaration = 'struct QKNormKernelWarp {'
    if qknorm.read_text().count(declaration) != 1:
        raise ValueError('QKNorm warp declaration changed')
    content = qknorm.read_text()
    content = content.replace('  static void\n  run(', (here / 'qknorm_describe.inc').read_text() + '  static void\n  run(', 2)
    if content.count('ember_describe(') != 2:
        raise ValueError('QKNorm descriptor coverage changed')
    qknorm.write_text(content)
    old = '        cuda_wrappers=[("qknorm", f"QKNormKernel<{args}>::run")],'
    new = '        cuda_wrappers=[("qknorm", f"QKNormKernel<{args}>::run"),\n                       ("ember_describe_qknorm", f"QKNormKernel<{args}>::ember_describe")],'
    replace_once(norm, old, new)
    for path, before in originals.items():
        print(f'{path}: {before} -> {hashlib.sha256(path.read_bytes()).hexdigest()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('isolated_sglang_root', type=Path)
    apply(parser.parse_args().isolated_sglang_root)
