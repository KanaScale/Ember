"""Intern complete node attributes within each binary template build.

Private Runtime build only. FOUNDRY_KERNEL_ATTR_COPY=1 enables the candidate;
FOUNDRY_KERNEL_ATTR_VERIFY=1 reads source/destination attributes for validation.
No attributes are omitted and no cache survives the template being built.
"""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = 'f2467bacf21b6153cb220e25223f8277af24a126df0bdf417866ef3d6620e9de'

SETUP = r'''
  const char* copy_env = std::getenv("FOUNDRY_KERNEL_ATTR_COPY");
  const bool copy_attrs = copy_env && copy_env[0] == '1';
  const char* verify_env = std::getenv("FOUNDRY_KERNEL_ATTR_VERIFY");
  const bool verify_attrs = verify_env && verify_env[0] == '1';
  const bf::BinCommonKernelAttrs* common = nullptr;
  if (bin_file.header.flags & bf::FLAG_HAS_COMMON_KERNEL_ATTRS)
    common = bin_file.section_ptr<bf::BinCommonKernelAttrs>(bf::SECTION_COMMON_KERNEL_ATTRS);
  const bf::BinKernelNode common_node = common ? common_attrs_as_node(*common) : bf::BinKernelNode{};
  std::unordered_map<std::string, CUgraphNode> attribute_sources;
  size_t original_sets = 0, actual_sets = 0, copies = 0, verified = 0;
'''

APPLY = r'''        if (!copy_attrs) {
          apply_binary_kernel_attrs(cuNode, entry.kernel.kna_flags, entry.kernel, true);
        } else {
          // Record the exact old setter sequence, including required-cluster
          // precedence and common attrs last. A donor uses that same sequence.
          KernelAttrList attrs;
          apply_binary_kernel_attrs(cuNode, entry.kernel.kna_flags, entry.kernel, true, &attrs);
          if (common)
            apply_binary_kernel_attrs(cuNode, common->flags, common_node, false, &attrs);
          original_sets += attrs.size();
          std::string key;
          auto append = [&](const auto& x) {
            key.append(reinterpret_cast<const char*>(&x), sizeof(x));
          };
          // Same function/context keeps implicit initial node attributes alike.
          // Do not share device-updatable nodes: their device handles are unique.
          append(u.kernel_params.func);
          append(u.kernel_params.kern);
          append(u.kernel_params.ctx);
          append(ka.has_cluster_dim);
          append(ka.clusterDimX); append(ka.clusterDimY); append(ka.clusterDimZ);
          for (const auto& a : attrs) { append(a.first); append(a.second); }
          auto donor = attribute_sources.find(key);
          if (attrs.size() > 1 && !(entry.kernel.ext_flags & bf::KNX_DEVICE_UPDATABLE) &&
              donor != attribute_sources.end()) {
            FOUNDRY_CU_CHECK(cuGraphKernelNodeCopyAttributes(cuNode, donor->second));
            ++copies;
            if (verify_attrs) {
              // Both unions are zeroed so unused bytes do not enter comparison.
              for (const auto& a : attrs) {
                CUkernelNodeAttrValue expected{}, actual{};
                FOUNDRY_CU_CHECK(cuGraphKernelNodeGetAttribute(donor->second, a.first, &expected));
                FOUNDRY_CU_CHECK(cuGraphKernelNodeGetAttribute(cuNode, a.first, &actual));
                FOUNDRY_CHECK(std::memcmp(&expected, &actual, sizeof(actual)) == 0,
                              "copied kernel attribute differs: ", int(a.first));
                ++verified;
              }
            }
          } else {
            for (const auto& a : attrs)
              FOUNDRY_CU_CHECK(cuGraphKernelNodeSetAttribute(cuNode, a.first, &a.second));
            actual_sets += attrs.size();
            if (!(entry.kernel.ext_flags & bf::KNX_DEVICE_UPDATABLE))
              attribute_sources.emplace(std::move(key), cuNode);
          }
        }
'''


def apply(root):
    path = root/'csrc/CUDAGraphParallel.cpp'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError('Foundry input source differs; inspect before applying')
    text = raw.decode()
    text = text.replace('void apply_binary_kernel_attrs(CUgraphNode n, uint32_t flags,',
                        'using KernelAttrList = std::vector<std::pair<CUkernelNodeAttrID, CUkernelNodeAttrValue>>;\n'
                        'void apply_binary_kernel_attrs(CUgraphNode n, uint32_t flags,', 1)
    text = text.replace('                               bool per_node) {',
                        '                               bool per_node, KernelAttrList* collect = nullptr) {', 1)
    text = text.replace('  auto set_attr = [](CUgraphNode n, CUkernelNodeAttrID id, const CUkernelNodeAttrValue& v) {\n'
                        '    FOUNDRY_CU_CHECK(cuGraphKernelNodeSetAttribute(n, id, &v));',
                        '  auto set_attr = [collect](CUgraphNode n, CUkernelNodeAttrID id, const CUkernelNodeAttrValue& v) {\n'
                        '    if (collect) collect->emplace_back(id, v);\n'
                        '    else FOUNDRY_CU_CHECK(cuGraphKernelNodeSetAttribute(n, id, &v));', 1)
    start = text.index('void CUDAGraph::build_template_graph_binary(')
    end = text.index('// Dependencies (v1 records', start)
    part = text[start:end]
    part = part.replace('  std::vector<CUgraphNode> kernel_nodes;',
                        SETUP+'\n  std::vector<CUgraphNode> kernel_nodes;', 1)
    part = part.replace('        apply_binary_kernel_attrs(cuNode, entry.kernel.kna_flags, entry.kernel, /*per_node=*/true);\n', APPLY, 1)
    part = part.replace('  if ((bin_file.header.flags & bf::FLAG_HAS_COMMON_KERNEL_ATTRS) && !kernel_nodes.empty()) {',
                        '  if (!copy_attrs && (bin_file.header.flags & bf::FLAG_HAS_COMMON_KERNEL_ATTRS) && !kernel_nodes.empty()) {', 1)
    part += r'''if (copy_attrs)
    fprintf(stderr, "[foundry ATTR COPY] original sets=%zu actual sets=%zu copies=%zu groups=%zu verified=%zu\n",
            original_sets, actual_sets, copies, attribute_sources.size(), verified);

  '''
    text = text[:start]+part+text[end:]
    assert 'KernelAttrList* collect = nullptr' in text and 'cuGraphKernelNodeCopyAttributes(cuNode' in text
    path.write_text(text)
    result = {'before_sha256': SOURCE_SHA256,
              'after_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'scope': 'binary template attributes; same-function/context donor; graph-local cache'}
    (root/'ember-attribute-patch.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source_root', type=Path)
    print(json.dumps(apply(parser.parse_args().source_root), indent=2))
