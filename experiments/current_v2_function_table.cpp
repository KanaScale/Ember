#include "current_v2_function_table.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ember {

void ResolvedCurrentV2Functions::require_live() const {
  for (const auto& check : checks_) check();
}

ResolvedCurrentV2Functions resolve_current_v2_functions(
    const ValidatedCurrentV2Graph& graph,
    const std::vector<CurrentFunctionLease>& current) {
  namespace bf = foundry::binary_format;
  const auto& file = graph.file_;
  if (!file.valid() || file.header.num_nodes != graph.node_count_) {
    throw std::invalid_argument("invalid current v2 graph owner");
  }
  std::unordered_map<uint64_t,
                     std::unordered_map<std::string, const CurrentFunctionLease*>> by_hash;
  for (const auto& lease : current) {
    if (!lease.binary_hash || lease.symbol.empty() || !lease.handle ||
        lease.binary_sha256.size() != 64 ||
        !std::all_of(lease.binary_sha256.begin(), lease.binary_sha256.end(),
                     [](char c) { return (c >= '0' && c <= '9') ||
                                          (c >= 'a' && c <= 'f'); }) ||
        !lease.module_owner ||
        !lease.require_live) {
      throw std::invalid_argument("incomplete current CUDA function lease");
    }
    if (!by_hash[lease.binary_hash].emplace(lease.symbol, &lease).second) {
      throw std::invalid_argument("duplicate current CUDA function identity");
    }
  }
  ResolvedCurrentV2Functions result;
  result.nodes_.reserve(graph.node_count_);
  std::unordered_set<const CurrentFunctionLease*> used;
  const auto* nodes = file.node_table();
  for (uint32_t index = 0; index < graph.node_count_; ++index) {
    const auto& node = nodes[index];
    if (node.type != bf::NODE_KERNEL) continue;
    const auto hash = file.kernel_binary_hash(index);
    const auto symbol = file.get_string(node.kernel.function_name_offset,
                                        node.kernel.function_name_length);
    auto found_hash = by_hash.find(hash);
    if (found_hash == by_hash.end() || !found_hash->second.count(symbol)) {
      throw std::invalid_argument("missing current CUDA function at node " +
                                  std::to_string(node.node_id) + ": " + symbol);
    }
    const auto* lease = found_hash->second.at(symbol);
    result.nodes_.push_back({node.node_id, lease->handle,
                             lease->library_kernel});
    if (used.insert(lease).second) {
      lease->require_live();
      result.owners_.push_back(lease->module_owner);
      result.checks_.push_back(lease->require_live);
    }
  }
  result.require_live();
  return result;
}

}  // namespace ember
