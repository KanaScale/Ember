// Included inside namespace foundry by the qualified BinaryGraphIO.cpp patch.
// Containers are read-only mapped; no rank-sized BinaryGraphFile is assembled.
namespace {
struct EmberMapping {
  const uint8_t* address = nullptr;
  size_t size = 0;
  explicit EmberMapping(const std::string& path, uint32_t expected_crc) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("Ember: cannot open section container " + path);
    struct stat st;
    if (fstat(fd, &st) || st.st_size < 328) {
      close(fd); throw std::runtime_error("Ember: truncated section container");
    }
    size = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) throw std::runtime_error("Ember: mmap failed");
    address = static_cast<const uint8_t*>(p);
    boost::crc_32_type crc;
    crc.process_bytes(address, size);
    if (crc.checksum() != expected_crc || memcmp(address, "EMBSEC01", 8) ||
        *reinterpret_cast<const uint32_t*>(address + 8) != 13 ||
        *reinterpret_cast<const uint32_t*>(address + 12) != 0) {
      munmap(p, size); address = nullptr;
      throw std::runtime_error("Ember: section identity/header mismatch");
    }
    uint64_t previous_end = 328;
    for (size_t i = 0; i < 13; ++i) {
      const auto& s = directory()[i];
      if (s.section_type != i || s._pad || s.offset < previous_end || s.offset % 8 ||
          s.offset > size || s.size > size - s.offset) {
        munmap(p, size); address = nullptr;
        throw std::runtime_error("Ember: invalid section range");
      }
      previous_end = s.offset + s.size;
    }
  }
  ~EmberMapping() { if (address) munmap(const_cast<uint8_t*>(address), size); }
  const binary_format::SectionEntry* directory() const {
    return reinterpret_cast<const binary_format::SectionEntry*>(address + 16);
  }
  const uint8_t* section(size_t i) const { return address + directory()[i].offset; }
};
struct EmberViews {
  std::shared_ptr<EmberMapping> common, binding;
  std::array<binary_format::SectionEntry, 11> directory;
};

BinaryGraphFile read_ember_template(const std::string& path) {
  namespace fs = std::filesystem;
  std::ifstream in(path);
  if (!in.is_open()) return {};
  std::stringstream stream;
  stream << in.rdbuf();
  auto value = boost::json::parse(stream.str());
  const auto& descriptor = value.as_object();
  int rank = descriptor.at("rank").to_number<int>();
  if (descriptor.at("format").to_number<int>() != 1 ||
      descriptor.at("world_size").to_number<int>() != 4 || rank < 0 || rank >= 4 ||
      fs::path(path).parent_path().filename() != "rank_" + std::to_string(rank))
    throw std::runtime_error("Ember: unsupported or wrong-rank descriptor");
  auto owner = std::make_shared<EmberViews>();
  auto root = fs::canonical(fs::path(path).parent_path().parent_path());
  auto load = [&](const char* key) {
    auto target = fs::canonical(fs::path(path).parent_path() /
                               std::string(descriptor.at(key).as_string().c_str()));
    auto relative = target.lexically_relative(root);
    if (relative.empty() || *relative.begin() == "..")
      throw std::runtime_error("Ember: section path escapes package");
    return std::make_shared<EmberMapping>(target.string(),
      descriptor.at(std::string(key) + "_crc32").to_number<uint32_t>());
  };
  owner->common = load("common");
  owner->binding = load("binding");
  BinaryGraphFile result;
  if (owner->common->directory()[11].size != sizeof(result.header))
    throw std::runtime_error("Ember: invalid graph header size");
  memcpy(&result.header, owner->common->section(11), sizeof(result.header));
  if (!binary_format::validate_header(result.header) || result.header.version != 2 ||
      result.header.num_sections != 11 || result.header.kernel_nodes_without_attrs != 0)
    throw std::runtime_error("Ember: unsupported graph header/attributes");
  for (size_t i = 0; i < 11; ++i) {
    bool rank_owned = i == 4 || i == 5 || i == 9;
    auto mapping = rank_owned ? owner->binding : owner->common;
    auto unused = rank_owned ? owner->common : owner->binding;
    if (unused->directory()[i].size != 0)
      throw std::runtime_error("Ember: duplicate ownership of graph section");
    owner->directory[i] = mapping->directory()[i];
    result.direct_views[i] = mapping->section(i);
  }
  if (owner->directory[1].size != size_t(result.header.num_nodes) * sizeof(binary_format::BinNodeEntry) ||
      owner->directory[2].size != size_t(result.header.num_dependencies) * sizeof(binary_format::BinDependency) ||
      owner->binding->directory()[12].size != size_t(result.header.num_nodes) * sizeof(uint64_t))
    throw std::runtime_error("Ember: graph count/identity dimensions mismatch");
  result.rank_binary_hashes = reinterpret_cast<const uint64_t*>(owner->binding->section(12));
  result.sections = owner->directory.data();
  result.direct_owner = owner;
  // Deliberately empty: callers consume the section pointers, never a full file.
  if (!result.data.empty()) throw std::runtime_error("Ember: unexpected materialization");
  fprintf(stderr, "[Ember direct template] rank=%d nodes=%u shared=%zu binding=%zu materialized=0\n",
          rank, result.header.num_nodes, owner->common->size, owner->binding->size);
  return result;
}
} // namespace
