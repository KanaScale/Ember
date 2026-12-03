"""Add the owned in-memory v2 graph builder to the isolated Foundry candidate."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil

EXPECTED = {
    'include/CUDAGraph.h': '3ff6cc940056e26d9cd2856554c9aab738813dcf1af6f8a7527772873a4f7e72',
    'csrc/CUDAGraphParallel.cpp': 'cfdf90f39b60c74990ac067fddf83546dedba0dd0c0d0fedc2737eab95751d26',
    'csrc/binding.cpp': '87cd23fccebed0c5eda1c352c9954bb6ffa38fefed0a4ef4a067fbbd83fccf2a',
    'setup.py': 'd6688d176573c2e48f023d0c5b0e9b9c0d67b408cae2c9f030eb20baa4c882aa',
}


def replace_once(data: str, old: str, new: str) -> str:
    if data.count(old) != 1:
        raise ValueError(f'expected one qualified source anchor, found {data.count(old)}: {old[:80]}')
    return data.replace(old, new)


def apply(root: Path, repo: Path) -> dict[str, str]:
    root, repo = root.resolve(), repo.resolve()
    for name, expected in EXPECTED.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'isolated Foundry source changed: {name}')
    candidate = Path(__file__).resolve().parent
    copies = {
        repo / 'experiments/current_v2_native_host_preflight.h': root / 'include/current_v2_native_host_preflight.h',
        repo / 'experiments/current_v2_function_table.h': root / 'include/current_v2_function_table.h',
        repo / 'experiments/current_v2_native_host_preflight.cpp': root / 'csrc/current_v2_native_host_preflight.cpp',
        repo / 'experiments/current_v2_function_table.cpp': root / 'csrc/current_v2_function_table.cpp',
        candidate / 'current_v2_direct_builder.inc': root / 'csrc/current_v2_direct_builder.inc',
        candidate / 'current_v2_binding.inc': root / 'csrc/current_v2_binding.inc',
    }
    for source, dest in copies.items():
        if not source.is_file() or dest.exists():
            raise ValueError(f'missing staging source or occupied candidate destination: {source} -> {dest}')

    header = (root / 'include/CUDAGraph.h').read_text(encoding='utf-8')
    header = replace_once(header, 'namespace foundry {\n',
        'namespace ember { class ValidatedCurrentV2Graph; class ResolvedCurrentV2Functions; }\n'
        'namespace foundry {\n')
    header = replace_once(header,
        '                                             int graph_id);\n',
        '                                             int graph_id,\n'
        '                                             const std::vector<std::variant<CUfunction, CUkernel>>*\n'
        '                                                 current_functions = nullptr);\n'
        '  static std::shared_ptr<CUDAGraph> build_current_direct_binary(\n'
        '      const ember::ValidatedCurrentV2Graph& validated,\n'
        '      const ember::ResolvedCurrentV2Functions& functions, MempoolId_t pool,\n'
        '      size_t expected_cursor);\n')
    header = replace_once(header,
        '  struct LoadedGraphResources {\n    std::vector<CUevent> created_events;\n',
        '  struct LoadedGraphResources {\n    std::vector<CUevent> created_events;\n'
        '    ~LoadedGraphResources() noexcept {\n'
        '      for (CUevent event : created_events) (void)cuEventDestroy(event);\n'
        '    }\n')

    parallel = (root / 'csrc/CUDAGraphParallel.cpp').read_text(encoding='utf-8')
    parallel = replace_once(parallel, '#include "BinaryGraphFormat.h"\n',
        '#include "BinaryGraphFormat.h"\n'
        '#include "current_v2_native_host_preflight.h"\n'
        '#include "current_v2_function_table.h"\n')
    parallel = replace_once(parallel,
        '                                               int graph_id) {\n',
        '                                               int graph_id,\n'
        '                                               const std::vector<std::variant<CUfunction, CUkernel>>*\n'
        '                                                   current_functions) {\n')
    parallel = replace_once(parallel,
        '  uint32_t num_nodes = bin_file.header.num_nodes;\n\n  auto data = std::make_unique<OnDemandData>();\n',
        '  uint32_t num_nodes = bin_file.header.num_nodes;\n'
        '  TORCH_CHECK(!current_functions || current_functions->size() == num_nodes,\n'
        '              "current CUDA function table/node count mismatch");\n\n'
        '  auto data = std::make_unique<OnDemandData>();\n')
    parallel = replace_once(parallel,
        '        auto func_handle_variant = query_function_handle(bin_file.kernel_binary_hash(idx), function_name);\n',
        '        auto func_handle_variant = current_functions\n'
        '            ? (*current_functions)[idx]\n'
        '            : query_function_handle(bin_file.kernel_binary_hash(idx), function_name);\n'
        '        TORCH_CHECK(!current_functions ||\n'
        '                        std::visit([](auto h) { return h != nullptr; }, func_handle_variant),\n'
        '                    "missing pre-resolved current function at node ", entry.node_id);\n')
    parallel = replace_once(parallel,
        'void CUDAGraph::link_on_demand_shared_exec(CUDAGraph& graph,\n',
        '#include "current_v2_direct_builder.inc"\n'
        'void CUDAGraph::link_on_demand_shared_exec(CUDAGraph& graph,\n')

    binding = (root / 'csrc/binding.cpp').read_text(encoding='utf-8')
    binding = replace_once(binding, '#include "hook.h"\n',
        '#include "hook.h"\n'
        '#include "current_v2_native_host_preflight.h"\n'
        '#include "current_v2_function_table.h"\n'
        '#include <map>\n')
    binding = replace_once(binding,
        'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n',
        '#include "current_v2_binding.inc"\n'
        'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n'
        '  py::class_<CurrentNativeGraph, std::shared_ptr<CurrentNativeGraph>>(m, "CurrentNativeGraph")\n'
        '      .def("replay", &CurrentNativeGraph::replay)\n'
        '      .def("set_replay_guard", &CurrentNativeGraph::set_replay_guard)\n'
        '      .def("replay_fast", &CurrentNativeGraph::replay_fast)\n'
        '      .def("close", &CurrentNativeGraph::close)\n'
        '      .def_property_readonly("kernel_count", [](const CurrentNativeGraph& graph) {\n'
        '        return graph.functions.nodes().size();\n'
        '      });\n'
        '  m.def("build_current_v2_graph", &build_current_v2_graph,\n'
        '        py::arg("sections_owner"), py::arg("pool"), py::arg("expected_cursor"));\n')

    setup = (root / 'setup.py').read_text(encoding='utf-8')
    setup = replace_once(setup, '                "csrc/BinaryGraphIO.cpp",\n',
        '                "csrc/BinaryGraphIO.cpp",\n'
        '                "csrc/current_v2_native_host_preflight.cpp",\n'
        '                "csrc/current_v2_function_table.cpp",\n')
    outputs = {'include/CUDAGraph.h': header,
               'csrc/CUDAGraphParallel.cpp': parallel,
               'csrc/binding.cpp': binding, 'setup.py': setup}
    for source, dest in copies.items():
        shutil.copy2(source, dest)
    for name, data in outputs.items():
        (root / name).write_text(data, encoding='utf-8')
    return {name: hashlib.sha256(data.encode()).hexdigest()
            for name, data in outputs.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('isolated_source', type=Path)
    parser.add_argument('ember_repo', type=Path)
    args = parser.parse_args()
    print(apply(args.isolated_source, args.ember_repo))
