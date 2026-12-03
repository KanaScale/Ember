#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "BinaryGraphFormat.h"

namespace foundry { class CUDAGraph; }

namespace ember {

struct CurrentFunctionLease;
class ResolvedCurrentV2Functions;

struct CurrentV2SectionView {
  const uint8_t* data = nullptr;
  size_t size = 0;
};

// CPU-only format proof. No caller-visible BinaryGraphFile or raw section/hash
// pointers. A future native builder needs a specifically reviewed friend API;
// this type is not a CUDA/resource/Ready attestation.
class ValidatedCurrentV2Graph final {
 public:
  ValidatedCurrentV2Graph() = delete;
  ValidatedCurrentV2Graph(const ValidatedCurrentV2Graph&) = delete;
  ValidatedCurrentV2Graph& operator=(const ValidatedCurrentV2Graph&) = delete;
  ValidatedCurrentV2Graph(ValidatedCurrentV2Graph&& other) noexcept;
  ValidatedCurrentV2Graph& operator=(ValidatedCurrentV2Graph&& other) noexcept;
  ~ValidatedCurrentV2Graph() = default;

  size_t node_count() const noexcept { return node_count_; }
#ifdef EMBER_CURRENT_V2_PREFLIGHT_TESTING
  int test_probe(uint32_t*, uint64_t*, uint8_t*) const;
#endif

 private:
  explicit ValidatedCurrentV2Graph(foundry::BinaryGraphFile&& file,
                                   size_t node_count) noexcept;
  friend ValidatedCurrentV2Graph make_current_v2_direct_graph(
      const uint8_t*, size_t, const uint64_t*, size_t);
  friend ValidatedCurrentV2Graph make_current_v2_direct_sections(
      const uint8_t*, size_t, const CurrentV2SectionView*, size_t,
      const uint64_t*, size_t);
  friend ResolvedCurrentV2Functions resolve_current_v2_functions(
      const ValidatedCurrentV2Graph&,
      const std::vector<CurrentFunctionLease>&);
  friend class foundry::CUDAGraph;

  foundry::BinaryGraphFile file_;
  size_t node_count_ = 0;

};

// Raw pointer buffers must remain alive and immutable throughout the call.
// The factory copies first, validates only its private copies, then publishes.
// Throws std::invalid_argument on malformed input. No path, CUDA, or fallback.
ValidatedCurrentV2Graph make_current_v2_direct_graph(
    const uint8_t* image, size_t image_size,
    const uint64_t* rank_binary_hashes, size_t hash_count);

// Accepts the producer's header and eleven independent in-memory sections.
// Header, section descriptors/bytes, and hashes must stay pinned and immutable
// throughout this call. Copies into an owned layout before validation/publication.
ValidatedCurrentV2Graph make_current_v2_direct_sections(
    const uint8_t* header, size_t header_size,
    const CurrentV2SectionView* sections, size_t section_count,
    const uint64_t* rank_binary_hashes, size_t hash_count);

}  // namespace ember

#ifdef EMBER_CURRENT_V2_PREFLIGHT_TESTING
// Narrow test-only C boundary. Production builds do not export these symbols.
extern "C" int ember_validate_current_v2_image(
    const uint8_t* image, size_t image_size,
    const uint64_t* rank_binary_hashes, size_t hash_count,
    char* error, size_t error_capacity);

extern "C" int ember_validate_current_v2_sections(
    const uint8_t* header, size_t header_size,
    const ember::CurrentV2SectionView* sections, size_t section_count,
    const uint64_t* rank_binary_hashes, size_t hash_count,
    char* error, size_t error_capacity);

// Test-only opaque owner lifetime probe; not a native build/Ready handle.
extern "C" void* ember_test_current_v2_owned_create(
    const uint8_t* image, size_t image_size,
    const uint64_t* rank_binary_hashes, size_t hash_count,
    char* error, size_t error_capacity);
extern "C" int ember_test_current_v2_owned_probe(
    const void* handle, uint32_t* first_node_id, uint64_t* first_hash,
    uint8_t* first_string_byte);
extern "C" void ember_test_current_v2_owned_destroy(void* handle);
extern "C" void* ember_test_current_v2_owned_move(void* handle);
#endif
