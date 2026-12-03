#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "current_v2_native_host_preflight.h"

namespace ember {

// The Framework must retain the CUDA module/library and its context for the
// lifetime of every graph using this table. The callback checks that lease
// immediately before native graph construction.
struct CurrentFunctionLease {
  uint64_t binary_hash = 0;
  std::string symbol;
  std::string binary_sha256;
  uintptr_t handle = 0;
  bool library_kernel = false;
  std::shared_ptr<void> module_owner;
  std::function<void()> require_live;
};

class ResolvedCurrentV2Functions final {
 public:
  struct Node {
    uint32_t node_id = 0;
    uintptr_t handle = 0;
    bool library_kernel = false;
  };

  const std::vector<Node>& nodes() const noexcept { return nodes_; }
  void require_live() const;

 private:
  friend ResolvedCurrentV2Functions resolve_current_v2_functions(
      const ValidatedCurrentV2Graph&, const std::vector<CurrentFunctionLease>&);
  std::vector<Node> nodes_;
  std::vector<std::shared_ptr<void>> owners_;
  std::vector<std::function<void()>> checks_;
};

// Resolves *every* kernel before a CUDA graph or function attribute is touched.
// There is deliberately no archive/hash-map fallback. Input leases must be
// created from current module bytes and verified current CUDA handles.
ResolvedCurrentV2Functions resolve_current_v2_functions(
    const ValidatedCurrentV2Graph& graph,
    const std::vector<CurrentFunctionLease>& current);

}  // namespace ember
