#include "current_v2_native_host_preflight.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ember {
namespace {

using namespace foundry::binary_format;
constexpr size_t kDirectoryEnd = sizeof(FileHeader) + SECTION_COUNT * sizeof(SectionEntry);
constexpr uint32_t kKnownFlags = FLAG_HAS_COMMON_KERNEL_ATTRS | FLAG_HAS_DEPENDENCIES |
    FLAG_HAS_ALLOCATOR_EVENTS | FLAG_HAS_OUTPUT_TENSORS |
    FLAG_HAS_GENERATORS | FLAG_COMPLETE_KERNEL_ATTRS;

[[noreturn]] void bad(const char* reason) { throw std::invalid_argument(reason); }

template <typename T> T read_at(const uint8_t* bytes, size_t size, size_t offset) {
  if (offset > size || sizeof(T) > size - offset) bad("truncated record");
  T result{};
  std::memcpy(&result, bytes + offset, sizeof(T));
  return result;
}

bool in_range(uint64_t offset, uint64_t length, uint64_t total) {
  return offset <= total && length <= total - offset;
}

struct Owner {
  std::vector<uint8_t> image;
  std::array<SectionEntry, SECTION_COUNT> directory{};
  std::vector<uint64_t> hashes;
};

}  // namespace

ValidatedCurrentV2Graph::ValidatedCurrentV2Graph(
    foundry::BinaryGraphFile&& file, size_t node_count) noexcept
    : file_(std::move(file)), node_count_(node_count) {}

ValidatedCurrentV2Graph::ValidatedCurrentV2Graph(
    ValidatedCurrentV2Graph&& other) noexcept
    : file_(std::move(other.file_)),
      node_count_(std::exchange(other.node_count_, 0)) {}

ValidatedCurrentV2Graph& ValidatedCurrentV2Graph::operator=(
    ValidatedCurrentV2Graph&& other) noexcept {
  if (this != &other) {
    file_ = std::move(other.file_);
    node_count_ = std::exchange(other.node_count_, 0);
  }
  return *this;
}

ValidatedCurrentV2Graph make_current_v2_direct_graph(
    const uint8_t* image, size_t image_size,
    const uint64_t* rank_binary_hashes, size_t hash_count) {
  if (!image || image_size < kDirectoryEnd) bad("missing or truncated v2 image");
  // The caller must keep raw buffers pinned and free of concurrent writes for
  // this copy. All validation and published pointers use only private bytes.
  auto owner = std::make_shared<Owner>();
  owner->image.assign(image, image + image_size);
  const uint8_t* bytes = owner->image.data();
  const auto header = read_at<FileHeader>(bytes, image_size, 0);
  if (std::memcmp(header.magic, MAGIC, sizeof(MAGIC)) != 0 ||
      header.version != FORMAT_VERSION) bad("expected exact CUGRAPH v2");
  if (header.num_sections != SECTION_COUNT || header.num_nodes == 0 ||
      header.flags & ~kKnownFlags ||
      !(header.flags & FLAG_COMPLETE_KERNEL_ATTRS) ||
      header.kernel_nodes_without_attrs != 0 ||
      std::any_of(std::begin(header.reserved), std::end(header.reserved),
                  [](uint8_t value) { return value != 0; })) {
    bad("unsupported v2 header/flags/reserved");
  }
  if (hash_count != header.num_nodes || !rank_binary_hashes) {
    bad("missing or wrong-size current rank hash array");
  }
  owner->hashes.assign(rank_binary_hashes, rank_binary_hashes + hash_count);
  const uint64_t* hashes = owner->hashes.data();

  std::array<SectionEntry, SECTION_COUNT> directory{};
  uint64_t previous_end = kDirectoryEnd;
  for (size_t i = 0; i < SECTION_COUNT; ++i) {
    auto entry = read_at<SectionEntry>(bytes, image_size,
                                       sizeof(FileHeader) + i * sizeof(SectionEntry));
    if (entry.section_type != i || entry._pad != 0 || entry.offset % 8 != 0 ||
        entry.offset < kDirectoryEnd || entry.offset < previous_end ||
        !in_range(entry.offset, entry.size, image_size)) {
      bad("invalid section type/order/padding/range/overlap");
    }
    directory[i] = entry;
    previous_end = entry.offset + entry.size;
  }
  const auto size_of = [&](SectionType type) { return directory[type].size; };
  const auto ptr_of = [&](SectionType type) { return bytes + directory[type].offset; };
  if (size_of(SECTION_NODE_TABLE) != uint64_t(header.num_nodes) * sizeof(BinNodeEntry) ||
      size_of(SECTION_DEPENDENCY_TABLE) != uint64_t(header.num_dependencies) * sizeof(BinDependency) ||
      size_of(SECTION_KERNEL_PARAM_INDEX) % sizeof(BinParamEntry) != 0 ||
      size_of(SECTION_GENERATORS_TABLE) != uint64_t(header.num_generators) * sizeof(BinGenerator) ||
      (size_of(SECTION_COMMON_KERNEL_ATTRS) != 0 &&
       size_of(SECTION_COMMON_KERNEL_ATTRS) != sizeof(BinCommonKernelAttrs))) {
    bad("invalid fixed-size section length");
  }
  const auto present = [&](uint32_t flag, SectionType section) {
    return bool(header.flags & flag) == bool(size_of(section));
  };
  if (!present(FLAG_HAS_COMMON_KERNEL_ATTRS, SECTION_COMMON_KERNEL_ATTRS) ||
      !present(FLAG_HAS_DEPENDENCIES, SECTION_DEPENDENCY_TABLE) ||
      !present(FLAG_HAS_ALLOCATOR_EVENTS, SECTION_ALLOCATOR_EVENTS) ||
      !present(FLAG_HAS_OUTPUT_TENSORS, SECTION_OUTPUT_TENSORS) ||
      !present(FLAG_HAS_GENERATORS, SECTION_GENERATORS_TABLE) ||
      size_of(SECTION_TOPOLOGY_KEY) == 0) {
    bad("header/section presence mismatch");
  }
  if (size_of(SECTION_COMMON_KERNEL_ATTRS)) {
    auto attrs = read_at<BinCommonKernelAttrs>(ptr_of(SECTION_COMMON_KERNEL_ATTRS),
                                               size_of(SECTION_COMMON_KERNEL_ATTRS), 0);
    if (attrs.flags & ~((1u << 9) - 1)) bad("unknown common kernel attribute");
  }

  // Strings are an explicit NUL-terminated table; node symbol bounds are
  // checked separately below. No guessed pointer bytes or JSON parsing here.
  uint32_t string_count = 0;
  for (uint64_t i = 0; i < size_of(SECTION_STRING_TABLE); ++i) {
    if (ptr_of(SECTION_STRING_TABLE)[i] == 0) ++string_count;
  }
  if (string_count != header.num_strings ||
      (size_of(SECTION_STRING_TABLE) &&
       ptr_of(SECTION_STRING_TABLE)[size_of(SECTION_STRING_TABLE) - 1] != 0)) {
    bad("invalid string table count/termination");
  }

  std::unordered_map<uint32_t, size_t> ids;
  ids.reserve(header.num_nodes);
  for (size_t i = 0; i < header.num_nodes; ++i) {
    const auto node = read_at<BinNodeEntry>(ptr_of(SECTION_NODE_TABLE),
                                            size_of(SECTION_NODE_TABLE), i * sizeof(BinNodeEntry));
    if (!ids.emplace(node.node_id, i).second ||
        node._pad[0] || node._pad[1] || node._pad[2]) {
      bad("duplicate node ID or nonzero node padding");
    }
    if (node.type == NODE_KERNEL) {
      const auto& k = node.kernel;
      if (!hashes[i] || k.binary_hash != hashes[i] ||
          k.function_name_length == 0 ||
          !in_range(k.function_name_offset, uint64_t(k.function_name_length) + 1,
                    size_of(SECTION_STRING_TABLE)) ||
          (k.function_name_offset != 0 &&
           ptr_of(SECTION_STRING_TABLE)[k.function_name_offset - 1] != 0) ||
          std::memchr(ptr_of(SECTION_STRING_TABLE) + k.function_name_offset,
                      0, k.function_name_length) != nullptr ||
          ptr_of(SECTION_STRING_TABLE)[size_t(k.function_name_offset) + k.function_name_length] != 0 ||
          k.kna_flags & ~((1u << 9) - 1) || k.ext_flags & ~3u ||
          k._kna_pad || k._ext_pad) {
        bad("invalid current kernel hash/symbol/attributes");
      }
      if (k.num_params == 0 || k.param_index_offset % sizeof(BinParamEntry) != 0 ||
          !in_range(k.param_index_offset, uint64_t(k.num_params) * sizeof(BinParamEntry),
                    size_of(SECTION_KERNEL_PARAM_INDEX))) {
        bad("kernel parameter index outside section");
      }
      const bool extra = k.arg_buffer_offset != std::numeric_limits<uint32_t>::max();
      if (extra ? (!k.arg_buffer_size ||
                   !in_range(k.arg_buffer_offset, k.arg_buffer_size,
                             size_of(SECTION_ARG_BUFFER_DATA)))
                : k.arg_buffer_size != 0) {
        bad("kernel extra buffer outside section");
      }
      uint64_t extra_cursor = 0;
      for (uint32_t j = 0; j < k.num_params; ++j) {
        auto param = read_at<BinParamEntry>(
            ptr_of(SECTION_KERNEL_PARAM_INDEX), size_of(SECTION_KERNEL_PARAM_INDEX),
            uint64_t(k.param_index_offset) + uint64_t(j) * sizeof(BinParamEntry));
        if (!param.size ||
            (extra ? (!in_range(param.data_offset, param.size, k.arg_buffer_size) ||
                      param.data_offset != extra_cursor)
                   : !in_range(param.data_offset, param.size,
                               size_of(SECTION_KERNEL_PARAM_DATA)))) {
          bad("kernel parameter span outside or incomplete");
        }
        if (extra) extra_cursor += param.size;
      }
      if (extra && extra_cursor != k.arg_buffer_size) bad("incomplete extra ABI byte span");
    } else if (node.type == NODE_MEMSET) {
      const auto& m = node.memset;
      if (hashes[i] != 0 || !m.dst || m._pad || m._pad2 ||
          (m.elementSize != 1 && m.elementSize != 2 && m.elementSize != 4) ||
          !m.width || !m.height || m.dst % m.elementSize ||
          m.width > std::numeric_limits<uint64_t>::max() / m.elementSize) {
        bad("invalid current memset parameters");
      }
      const uint64_t row_bytes = m.width * m.elementSize;
      if (m.height > 1 &&
          (m.pitch < row_bytes || m.pitch % m.elementSize ||
           m.height - 1 > (std::numeric_limits<uint64_t>::max() - row_bytes) / m.pitch)) {
        bad("invalid current memset pitch/span");
      }
      const uint64_t span = m.height == 1 ? row_bytes : (m.height - 1) * m.pitch + row_bytes;
      if (m.dst > std::numeric_limits<uint64_t>::max() - span) {
        bad("current memset address overflow");
      }
    } else if (node.type == NODE_EVENT_RECORD || node.type == NODE_EVENT_WAIT) {
      if (hashes[i] != 0 ||
          (node.event.flags != 0 && node.event.flags != 2)) {
        bad("non-kernel hash or unsupported event flags");
      }
    } else {
      bad("unsupported v2 node kind");
    }
  }

  std::vector<std::vector<size_t>> children(header.num_nodes);
  std::vector<size_t> indegree(header.num_nodes, 0);
  std::unordered_set<std::string> edge_keys;
  edge_keys.reserve(header.num_dependencies);
  for (size_t i = 0; i < header.num_dependencies; ++i) {
    auto edge = read_at<BinDependency>(ptr_of(SECTION_DEPENDENCY_TABLE),
                                       size_of(SECTION_DEPENDENCY_TABLE),
                                       i * sizeof(BinDependency));
    auto from = ids.find(edge.from_id), to = ids.find(edge.to_id);
    if (from == ids.end() || to == ids.end() || from->second == to->second ||
        edge._pad != 0 ||
        !((edge.from_port == 0 && edge.to_port == 0 && edge.edge_type == 0) ||
          (edge.from_port == 1 && edge.to_port == 0 && edge.edge_type == 1))) {
      bad("invalid dependency endpoint or PDL encoding");
    }
    if (!edge_keys.emplace(reinterpret_cast<const char*>(&edge), sizeof(edge)).second) {
      bad("duplicate v2 dependency edge");
    }
    children[from->second].push_back(to->second);
    ++indegree[to->second];
  }
  std::vector<size_t> ready;
  for (size_t i = 0; i < indegree.size(); ++i) if (!indegree[i]) ready.push_back(i);
  size_t visited = 0;
  while (!ready.empty()) {
    size_t id = ready.back();
    ready.pop_back();
    ++visited;
    for (size_t child : children[id]) if (--indegree[child] == 0) ready.push_back(child);
  }
  if (visited != header.num_nodes) bad("cyclic v2 dependency graph");

  owner->directory = directory;
  foundry::BinaryGraphFile file;
  file.header = header;
  file.direct_owner = owner;
  file.sections = owner->directory.data();
  file.rank_binary_hashes = owner->hashes.data();
  for (size_t i = 0; i < SECTION_COUNT; ++i) {
    file.direct_views[i] = owner->image.data() + directory[i].offset;
  }
  // Only now is it safe to use the qualified reader's unchecked accessor.
  for (size_t i = 0; i < hash_count; ++i) {
    if (file.kernel_binary_hash(i) != owner->hashes[i]) bad("hash owner failure");
  }
  return ValidatedCurrentV2Graph(std::move(file), hash_count);
}

ValidatedCurrentV2Graph make_current_v2_direct_sections(
    const uint8_t* header, size_t header_size,
    const CurrentV2SectionView* sections, size_t section_count,
    const uint64_t* rank_binary_hashes, size_t hash_count) {
  if (!header || header_size != sizeof(FileHeader) || !sections ||
      section_count != SECTION_COUNT) bad("missing v2 header or eleven section views");
  std::vector<uint8_t> image(kDirectoryEnd, 0);
  std::memcpy(image.data(), header, sizeof(FileHeader));
  for (size_t i = 0; i < SECTION_COUNT; ++i) {
    if (!sections[i].data && sections[i].size) bad("null nonempty section view");
    if (sections[i].size > std::numeric_limits<uint32_t>::max() ||
        image.size() > std::numeric_limits<size_t>::max() - 7 ||
        sections[i].size > std::numeric_limits<size_t>::max() - image.size() - 7) {
      bad("section view too large");
    }
    SectionEntry entry{};
    entry.section_type = static_cast<uint32_t>(i);
    entry.offset = image.size();
    entry.size = sections[i].size;
    std::memcpy(image.data() + sizeof(FileHeader) + i * sizeof(SectionEntry),
                &entry, sizeof(entry));
    if (entry.size) image.insert(image.end(), sections[i].data,
                                 sections[i].data + sections[i].size);
    image.resize((image.size() + 7) & ~size_t(7), 0);
  }
  return make_current_v2_direct_graph(image.data(), image.size(),
                                      rank_binary_hashes, hash_count);
}

#ifdef EMBER_CURRENT_V2_PREFLIGHT_TESTING
int ValidatedCurrentV2Graph::test_probe(
    uint32_t* first_node_id, uint64_t* first_hash,
    uint8_t* first_string_byte) const {
  if (!first_node_id || !first_hash || !first_string_byte || !node_count_ ||
      !file_.valid() ||
      file_.section_size(foundry::binary_format::SECTION_STRING_TABLE) == 0) return 0;
  *first_node_id = file_.node_table()[0].node_id;
  *first_hash = file_.kernel_binary_hash(0);
  *first_string_byte = static_cast<uint8_t>(file_.string_table()[0]);
  return 1;
}
#endif

}  // namespace ember

#ifdef EMBER_CURRENT_V2_PREFLIGHT_TESTING
namespace {
void write_error(char* error, size_t capacity, const char* message) {
  if (error && capacity) {
    std::strncpy(error, message, capacity - 1);
    error[capacity - 1] = 0;
  }
}
}

extern "C" int ember_validate_current_v2_image(
    const uint8_t* image, size_t image_size,
    const uint64_t* rank_binary_hashes, size_t hash_count,
    char* error, size_t error_capacity) {
  try {
    (void)ember::make_current_v2_direct_graph(
        image, image_size, rank_binary_hashes, hash_count);
    write_error(error, error_capacity, "");
    return 1;
  } catch (const std::exception& exc) {
    write_error(error, error_capacity, exc.what());
    return 0;
  }
}

extern "C" int ember_validate_current_v2_sections(
    const uint8_t* header, size_t header_size,
    const ember::CurrentV2SectionView* sections, size_t section_count,
    const uint64_t* rank_binary_hashes, size_t hash_count,
    char* error, size_t error_capacity) {
  try {
    (void)ember::make_current_v2_direct_sections(
        header, header_size, sections, section_count,
        rank_binary_hashes, hash_count);
    write_error(error, error_capacity, "");
    return 1;
  } catch (const std::exception& exc) {
    write_error(error, error_capacity, exc.what());
    return 0;
  }
}

extern "C" void* ember_test_current_v2_owned_create(
    const uint8_t* image, size_t image_size,
    const uint64_t* rank_binary_hashes, size_t hash_count,
    char* error, size_t error_capacity) {
  try {
    auto result = ember::make_current_v2_direct_graph(
        image, image_size, rank_binary_hashes, hash_count);
    write_error(error, error_capacity, "");
    return new ember::ValidatedCurrentV2Graph(std::move(result));
  } catch (const std::exception& exc) {
    write_error(error, error_capacity, exc.what());
    return nullptr;
  }
}

extern "C" int ember_test_current_v2_owned_probe(
    const void* handle, uint32_t* first_node_id, uint64_t* first_hash,
    uint8_t* first_string_byte) {
  if (!handle || !first_node_id || !first_hash || !first_string_byte) return 0;
  const auto* result = static_cast<const ember::ValidatedCurrentV2Graph*>(handle);
  return result->test_probe(first_node_id, first_hash, first_string_byte);
}

extern "C" void ember_test_current_v2_owned_destroy(void* handle) {
  delete static_cast<ember::ValidatedCurrentV2Graph*>(handle);
}

extern "C" void* ember_test_current_v2_owned_move(void* handle) {
  if (!handle) return nullptr;
  auto* old = static_cast<ember::ValidatedCurrentV2Graph*>(handle);
  auto* moved = new ember::ValidatedCurrentV2Graph(std::move(*old));
  delete old;
  return moved;
}
#endif
