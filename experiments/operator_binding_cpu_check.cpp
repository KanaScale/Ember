// Exercise the same reader used by Runtime without loading CUDA or a model.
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
int main(int argc,char** argv) {
  if (argc!=2) return 2;
  std::ifstream in(argv[1]); std::stringstream text; text<<in.rdbuf();
  auto descriptor=boost::json::parse(text.str()).as_object();
  auto view=foundry::read_ember_template(argv[1]);
  if (!view.valid() || !view.data.empty()) throw std::runtime_error("unexpected archive materialization");
  for (const auto& item : descriptor.at("memset_bindings").as_array()) {
    const auto& p=item.as_object().at("params").as_object();
    const auto& node=view.node_table()[item.as_object().at("node").to_number<size_t>()].memset;
    if (node.dst!=p.at("dst").to_number<uint64_t>() || node.width!=p.at("width").to_number<uint64_t>() ||
        node.elementSize!=p.at("elementSize").to_number<uint32_t>() || node.height!=p.at("height").to_number<uint64_t>() ||
        node.pitch!=p.at("pitch").to_number<uint64_t>() || node.value!=p.at("value").to_number<uint32_t>())
      throw std::runtime_error("typed node fields differ from binding");
  }
  std::cout<<"typed memset bindings passed; full archive materialization=0\n";
}
