"""Add checked live-module symbol discovery to the isolated Foundry candidate."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil


EXPECTED = {
    'csrc/hook.cpp': '27bbd2fa5f7a175fb045a98cee92698f229ffde44b2ece8646e416f8cabd9121',
    'include/hook.h': 'fbe1b1b3b721116c77c3963175c2c4486e59fb06c7ef22e5302c7c9e702b1c23',
    'csrc/binding.cpp': '1982b513c7a1d3959141b8c9c7a4c3a7a842ce52aeef9afc5555d809e2663693',
}


def _once(data: str, old: str, new: str) -> str:
    if data.count(old) != 1:
        raise ValueError(f'isolated Foundry source anchor changed: {old[:60]}')
    return data.replace(old, new)


def apply(root: Path, inc: Path) -> dict[str, str]:
    root = root.resolve()
    inc = inc.resolve()
    if not inc.is_file() or (root / 'csrc/current_function_lookup.inc').exists():
        raise ValueError('current lookup include missing or candidate already patched')
    source = {}
    for name, expected in EXPECTED.items():
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'isolated Foundry source changed: {name}')
        source[name] = path.read_text(encoding='utf-8')
    hook = _once(source['csrc/hook.cpp'], '#include <variant>\n',
                 '#include <variant>\n#include <type_traits>\n#include <utility>\n')
    hook = _once(hook, 'bool copy_current_binary_for_handle(',
                 '#include "current_function_lookup.inc"\n\n'
                 'bool copy_current_binary_for_handle(')
    header = _once(source['include/hook.h'],
                   'bool copy_current_binary_for_handle(',
                   'struct CurrentFunctionCandidate {\n'
                   '  uint64_t binary_hash;\n'
                   '  uintptr_t binary_handle;\n'
                   '  uintptr_t function_handle;\n'
                   '  bool library_kernel;\n'
                   '};\n'
                   'std::vector<CurrentFunctionCandidate> find_current_functions(\n'
                   '    const std::string& symbol);\n\n'
                   'bool copy_current_binary_for_handle(')
    binding = _once(source['csrc/binding.cpp'],
                    '  m.def("copy_current_binary_for_handle",',
                    '  m.def("find_current_functions", [](const std::string& symbol) {\n'
                    '    py::list result;\n'
                    '    for (const auto& item : ::foundry::find_current_functions(symbol)) {\n'
                    '      py::dict row;\n'
                    '      row["binary_hash"] = item.binary_hash;\n'
                    '      row["binary_handle"] = item.binary_handle;\n'
                    '      row["function_handle"] = item.function_handle;\n'
                    '      row["library_kernel"] = item.library_kernel;\n'
                    '      result.append(row);\n'
                    '    }\n'
                    '    return result;\n'
                    '  }, py::arg("symbol"),\n'
                    '  "Find a function in current loaded CUDA modules; no archive map fallback");\n'
                    '  m.def("copy_current_binary_for_handle",')
    output = {'csrc/hook.cpp': hook, 'include/hook.h': header,
              'csrc/binding.cpp': binding}
    shutil.copy2(inc, root / 'csrc/current_function_lookup.inc')
    for name, data in output.items():
        (root / name).write_text(data, encoding='utf-8')
    return {name: hashlib.sha256(data.encode()).hexdigest()
            for name, data in output.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('isolated_source', type=Path)
    parser.add_argument('include', type=Path)
    args = parser.parse_args()
    print(apply(args.isolated_source, args.include))
