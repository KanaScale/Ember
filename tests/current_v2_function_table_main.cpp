#include "current_v2_function_table.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::ifstream input(argv[1], std::ios::binary);
  std::vector<uint8_t> image((std::istreambuf_iterator<char>(input)), {});
  if (image.empty()) return 3;
  const auto* header = reinterpret_cast<const foundry::binary_format::FileHeader*>(image.data());
  const auto* directory = reinterpret_cast<const foundry::binary_format::SectionEntry*>(
      image.data() + sizeof(*header));
  const auto* nodes = reinterpret_cast<const foundry::binary_format::BinNodeEntry*>(
      image.data() + directory[foundry::binary_format::SECTION_NODE_TABLE].offset);
  const char* strings = reinterpret_cast<const char*>(
      image.data() + directory[foundry::binary_format::SECTION_STRING_TABLE].offset);
  std::vector<uint64_t> hashes(header->num_nodes, 0);
  std::set<std::pair<uint64_t, std::string>> keys;
  for (uint32_t i = 0; i < header->num_nodes; ++i) {
    if (nodes[i].type != foundry::binary_format::NODE_KERNEL) continue;
    const auto& kernel = nodes[i].kernel;
    hashes[i] = kernel.binary_hash;
    keys.emplace(kernel.binary_hash,
                 std::string(strings + kernel.function_name_offset,
                             kernel.function_name_length));
  }
  auto graph = ember::make_current_v2_direct_graph(
      image.data(), image.size(), hashes.data(), hashes.size());
  auto alive = std::make_shared<bool>(true);
  std::vector<ember::CurrentFunctionLease> leases;
  uintptr_t handle = 1;
  for (const auto& key : keys) {
    ember::CurrentFunctionLease lease;
    lease.binary_hash = key.first;
    lease.symbol = key.second;
    lease.binary_sha256 = std::string(64, 'a');
    lease.handle = handle++;
    lease.module_owner = alive;
    lease.require_live = [alive] {
      if (!*alive) throw std::runtime_error("module lease expired");
    };
    leases.push_back(std::move(lease));
  }
  auto resolved = ember::resolve_current_v2_functions(graph, leases);
  if (resolved.nodes().size() != 1094 || leases.empty()) return 4;
  auto incomplete = leases;
  incomplete.pop_back();
  bool missed = false;
  try {
    (void)ember::resolve_current_v2_functions(graph, incomplete);
  } catch (const std::invalid_argument& error) {
    missed = std::string(error.what()).find("missing current CUDA function at node ") == 0;
  }
  if (!missed) return 5;
  auto duplicate = leases;
  duplicate.push_back(leases.back());
  bool rejected_duplicate = false;
  try {
    (void)ember::resolve_current_v2_functions(graph, duplicate);
  } catch (const std::invalid_argument& error) {
    rejected_duplicate = std::string(error.what()).find("duplicate current") == 0;
  }
  if (!rejected_duplicate) return 6;
  *alive = false;
  bool stale = false;
  try {
    resolved.require_live();
  } catch (const std::runtime_error&) {
    stale = true;
  }
  if (!stale) return 7;
  std::cout << "graph_nodes=" << header->num_nodes
            << " kernels=" << resolved.nodes().size()
            << " unique_functions=" << leases.size()
            << " missing_last=rejected duplicate=rejected stale=rejected\n";
  return 0;
}
