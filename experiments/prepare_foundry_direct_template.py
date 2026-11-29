"""Apply a source-hash-checked direct section-view adapter in an isolated build."""
import argparse
import hashlib
from pathlib import Path

EXPECTED = {
    'include/BinaryGraphFormat.h': '1854cda67e52406f9a34c99f997067468bbe304152a54b0c2368bde8e8c66be0',
    'csrc/BinaryGraphIO.cpp': '951a40913242e9127864c0b5cf2e59d3291be92bc247057fe0b530318b31d89f',
    'csrc/CUDAGraphParallel.cpp': '5d6a94c36e51b830639c6e8b2ce0182b7f42b0af05976e28bd0514a8e6310218',
}


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'patch anchor not unique: {old[:90]}')
    return text.replace(old, new)


def patch(source):
    texts = {}
    for name, expected in EXPECTED.items():
        raw = (source / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f'unqualified source: {name}')
        texts[name] = raw.decode().replace('\r\n', '\n')
    header = texts['include/BinaryGraphFormat.h']
    header = replace_once(header, '#include <string>', '#include <string>\n#include <array>\n#include <memory>\n#include <vector>')
    header = replace_once(header, '  // Section accessors', '''  // Owned mappings keep shared section views alive through background builds.
  std::shared_ptr<void> direct_owner;
  const uint8_t* direct_views[11]{};
  const uint64_t* rank_binary_hashes = nullptr;
  uint64_t kernel_binary_hash(size_t index) const {
    return direct_owner ? rank_binary_hashes[index] : node_table()[index].kernel.binary_hash;
  }

  // Section accessors''')
    header = replace_once(header, '    return reinterpret_cast<const T*>(data.data() + sections[type].offset);',
        '    return reinterpret_cast<const T*>(direct_owner ? direct_views[type] : data.data() + sections[type].offset);')
    header = replace_once(header, 'return !data.empty() && sections != nullptr;',
        'return (direct_owner || !data.empty()) && sections != nullptr;')
    texts['include/BinaryGraphFormat.h'] = header
    io = texts['csrc/BinaryGraphIO.cpp']
    io = replace_once(io, '#include <cstring>', '''#include <cstring>
#include <array>
#include <filesystem>
#include <stdexcept>
#include <boost/crc.hpp>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>''')
    anchor = 'BinaryGraphFile read_binary_graph_file(const std::string& bin_path) {'
    io = replace_once(io, anchor, '''#include "EmberDirectTemplate.inc"

''' + anchor + '''
  if (bin_path.size() >= 8 && bin_path.substr(bin_path.size() - 8) == ".cugraph") {
    auto direct = read_ember_template(bin_path.substr(0, bin_path.size() - 8) + ".ert");
    if (direct.valid()) return direct;
  }''')
    texts['csrc/BinaryGraphIO.cpp'] = io
    parallel = texts['csrc/CUDAGraphParallel.cpp']
    parallel = replace_once(parallel, 'query_function_handle(k.binary_hash, function_name)',
                            'query_function_handle(bin_file.kernel_binary_hash(idx), function_name)')
    parallel = replace_once(parallel, 'query_function_handle(k.binary_hash,\n',
                            'query_function_handle(b.kernel_binary_hash(idx),\n')
    texts['csrc/CUDAGraphParallel.cpp'] = parallel
    for name, text in texts.items():
        (source / name).write_text(text, encoding='utf-8', newline='\n')
    (source / 'csrc/EmberDirectTemplate.inc').write_bytes(
        Path(__file__).with_name('direct_template_reader.inc').read_bytes())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    args = p.parse_args()
    patch(args.source)
