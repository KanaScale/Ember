"""Apply the current-binary export seam to an isolated qualified Foundry v2 copy.

This does not modify the qualified build or load any target-rank graph archive.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


EXPECTED = {
    'csrc/hook.cpp': '29300c4cf54fa425efee2d1d67481baa5f8d4423fb8fefe15251fd8137ba6281',
    'include/hook.h': 'afc3990a6187139c6acac25f327d46510389f254df925762ef9dd39e6dd72b64',
}


def replace_once(data: str, old: str, new: str) -> str:
    if data.count(old) != 1:
        raise ValueError(f'expected one qualified source anchor, found {data.count(old)}: {old[:80]}')
    return data.replace(old, new)


def apply(root: Path) -> dict[str, str]:
    root = root.resolve()
    if not (root / 'csrc/hook.cpp').is_file() or not (root / 'include/hook.h').is_file():
        raise ValueError('isolated qualified Foundry source copy required')
    for name, expected in EXPECTED.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'qualified source identity mismatch: {name}')
    header = (root / 'include/hook.h').read_text(encoding='utf-8')
    header = replace_once(header, '#include <variant>\n',
                          '#include <variant>\n#include <vector>\n')
    header = replace_once(header,
        'std::variant<CUfunction, CUkernel> query_function_handle(uint64_t binary_hash,\n',
        'bool copy_current_binary_for_handle(std::variant<CUmodule, CUlibrary> handle,\n'
        '                                    uint64_t* hash, std::vector<uint8_t>* binary);\n'
        'std::variant<CUfunction, CUkernel> query_function_handle(uint64_t binary_hash,\n')
    hook = (root / 'csrc/hook.cpp').read_text(encoding='utf-8')
    hook = replace_once(hook,
        'std::variant<CUfunction, CUkernel> query_function_handle(uint64_t binary_hash,\n',
        'bool copy_current_binary_for_handle(std::variant<CUmodule, CUlibrary> handle,\n'
        '                                    uint64_t* hash, std::vector<uint8_t>* binary) {\n'
        '  if (!hash || !binary) return false;\n'
        '  uint64_t current_hash = 0;\n'
        '  if (!module_or_library_handle_to_hash.cvisit(handle,\n'
        '      [&](const auto& pair) { current_hash = pair.second; })) return false;\n'
        '  std::vector<uint8_t> current_bytes;\n'
        '  if (!binary_hash_to_metadata.cvisit(current_hash,\n'
        '      [&](const auto& pair) { current_bytes = pair.second.binary_data; })) return false;\n'
        '  if (current_bytes.empty() || compute_hash(current_bytes) != current_hash) return false;\n'
        '  *hash = current_hash;\n'
        '  *binary = std::move(current_bytes);\n'
        '  return true;\n'
        '}\n\n'
        'std::variant<CUfunction, CUkernel> query_function_handle(uint64_t binary_hash,\n')
    binding_path = root / 'csrc/binding.cpp'
    binding = binding_path.read_text(encoding='utf-8')
    binding = replace_once(binding,
        '      py::arg("folder_path"), "Pack all loaded fatbins/cubins to the specified folder");\n',
        '      py::arg("folder_path"), "Pack all loaded fatbins/cubins to the specified folder");\n'
        '  m.def("copy_current_binary_for_handle",\n'
        '      [](uint64_t raw, bool library) {\n'
        '        uint64_t hash = 0;\n'
        '        std::vector<uint8_t> binary;\n'
        '        auto handle = library ? std::variant<CUmodule, CUlibrary>(reinterpret_cast<CUlibrary>(raw))\n'
        '                              : std::variant<CUmodule, CUlibrary>(reinterpret_cast<CUmodule>(raw));\n'
        '        TORCH_CHECK(::foundry::copy_current_binary_for_handle(handle, &hash, &binary),\n'
        '                    "current CUDA module/library bytes unavailable");\n'
        '        return py::make_tuple(hash, py::bytes(reinterpret_cast<const char*>(binary.data()),\n'
        '                                              binary.size()));\n'
        '      }, py::arg("handle"), py::arg("library"),\n'
        '      "Copy current JIT module bytes from its live CUDA handle; never reads a graph archive");\n')
    outputs = {'include/hook.h': header, 'csrc/hook.cpp': hook,
               'csrc/binding.cpp': binding}
    for name, data in outputs.items():
        (root / name).write_text(data, encoding='utf-8')
    return {name: hashlib.sha256(data.encode()).hexdigest()
            for name, data in outputs.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('isolated_source', type=Path)
    print(apply(parser.parse_args().isolated_source))
