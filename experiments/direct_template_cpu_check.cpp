// CPU-only compilation of the exact section reader, checked against all source
// graphs. Reference files are read only by this verifier, not by direct LOAD.
#include <array>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <iostream>
#include <boost/json.hpp>
#include <boost/json/src.hpp>
#include <boost/crc.hpp>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "BinaryGraphFormat.h"
namespace foundry {
#include "direct_template_reader.inc"
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  namespace fs = std::filesystem;
  size_t graphs = 0, nodes = 0;
  for (int rank = 0; rank < 4; ++rank) {
    auto rank_name = "rank_" + std::to_string(rank);
    for (const auto& item : fs::directory_iterator(fs::path(argv[1]) / rank_name)) {
      if (item.path().extension() != ".ert") continue;
      auto view = foundry::read_ember_template(item.path().string());
      if (!view.valid() || !view.data.empty() || !view.direct_owner)
        throw std::runtime_error("not a direct section view");
      auto original = fs::path(argv[2]) / rank_name / item.path().filename().replace_extension(".cugraph");
      std::ifstream in(original, std::ios::binary | std::ios::ate);
      if (!in.is_open()) throw std::runtime_error("missing reference");
      std::vector<uint8_t> raw(in.tellg());
      in.seekg(0); in.read(reinterpret_cast<char*>(raw.data()), raw.size());
      if (memcmp(raw.data(), &view.header, 64)) throw std::runtime_error("header mismatch");
      const auto* directory = reinterpret_cast<const foundry::binary_format::SectionEntry*>(raw.data()+64);
      auto* table = reinterpret_cast<foundry::binary_format::BinNodeEntry*>(raw.data()+directory[1].offset);
      for (size_t i = 0; i < view.header.num_nodes; ++i) {
        if (table[i].type == foundry::binary_format::NODE_KERNEL) {
          if (table[i].kernel.binary_hash != view.kernel_binary_hash(i))
            throw std::runtime_error("rank binary identity mismatch");
          table[i].kernel.binary_hash = 0;
        }
      }
      for (size_t i = 0; i < 11; ++i) {
        auto type = static_cast<foundry::binary_format::SectionType>(i);
        if (directory[i].size != view.section_size(type) ||
            memcmp(raw.data()+directory[i].offset, view.section_ptr(type), directory[i].size))
          throw std::runtime_error("section differs from reference");
      }
      ++graphs; nodes += view.header.num_nodes;
    }
  }
  if (graphs != 256) throw std::runtime_error("unexpected graph coverage");
  std::cout << "{\"all_passed\":true,\"graphs\":" << graphs
            << ",\"nodes\":" << nodes << ",\"materialized_graph_bytes\":0}\n";
}
