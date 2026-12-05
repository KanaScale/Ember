"""Apply the bounded memory-node prewarm change to the qualified Foundry source.

Build in a private source copy, never in the qualified runtime directory. This
changes the runtime identity and requires a fresh Ember SAVE. No graph is replayed.
"""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = '09210b27ddd1aded3f8b07aa1feb66433757c0590975bf4dcd22c32aa81c179f'

STORAGE = r'''
// This owner is constructed on the dedicated prewarm thread. The hook's
// allocation region is thread-local and disabled there: scratch does not consume
// the framework's deterministic VMM cursor. Never launch these scratch graphs.
struct PrewarmResources {
  CUdeviceptr scratch = 0;
  std::vector<cudaGraphExec_t> execs;
  explicit PrewarmResources(bool memory_nodes) {
    if (memory_nodes)
      FOUNDRY_CU_CHECK(cuMemAlloc_v2(&scratch, 2));
  }
  void destroy_execs() {
    for (auto exec : execs)
      cudaGraphExecDestroy(exec);
    execs.clear();
  }
  ~PrewarmResources() {
    destroy_execs();
    if (scratch)
      cuMemFree_v2(scratch);
  }
};

'''

MEMORY_NODES = r'''    } else if (scratch && e.type == bf::NODE_MEMCPY &&
               e.memcpy.srcMemoryType == CU_MEMORYTYPE_DEVICE &&
               e.memcpy.dstMemoryType == CU_MEMORYTYPE_DEVICE) {
      // Instantiate the real resource class/dependencies using live private
      // endpoints. Saved model/IPC addresses are not mapped at this early stage.
      // One byte is enough to request DMA resources; this is not data warmup.
      CUDA_MEMCPY3D p{};
      p.srcMemoryType = p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
      p.srcDevice = scratch;
      p.dstDevice = scratch + 1;
      p.WidthInBytes = p.Height = p.Depth = 1;
      r = cuGraphAddMemcpyNode(&n, g, nullptr, 0, &p, ctx);
    } else if (scratch && e.type == bf::NODE_MEMSET) {
      CUDA_MEMSET_NODE_PARAMS p{};
      p.dst = scratch + 1;
      p.elementSize = p.width = p.height = 1;
      r = cuGraphAddMemsetNode(&n, g, nullptr, 0, &p, ctx);
    } else {
      r = cuGraphAddEmptyNode(&n, g, nullptr, 0);
    }
'''


def apply(root):
    path = root / 'csrc/CUDAGraphParallel.cpp'
    original = path.read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        raise ValueError('Foundry source differs from the qualified input')
    text = original.decode().replace('\r\n', '\n')
    start = text.index('// Kernel-only copy of one archive graph')
    end = text.index('// Phase 2 (instantiate thread, before its first instantiate)', start)
    section = text[start:end]
    section = STORAGE + section.replace(
        '// Kernel-only copy of one archive graph (non-kernel nodes -> empty nodes, same edges),',
        '// Resource copy of one archive graph (kernels, D2D copies, memsets, same edges),')
    section = section.replace('size_t* num_nodes) {', 'CUdeviceptr scratch, size_t* num_nodes) {', 1)
    section = section.replace('    } else {\n      r = cuGraphAddEmptyNode(&n, g, nullptr, 0);\n    }\n',
                              MEMORY_NODES, 1)
    section = section.replace('  std::vector<cudaGraphExec_t> execs;\n  size_t nodes = 0;', '''  const char* memory_env = std::getenv("FOUNDRY_EXEC_POOL_PREWARM_MEMORY");
  PrewarmResources resources(!(memory_env && memory_env[0] == '0'));
  auto& execs = resources.execs;
  fprintf(stderr, "[foundry] exec pool prewarm memory nodes: %s (private scratch, no replay)\\n",
          resources.scratch ? "D2D+memset" : "disabled");
  size_t nodes = 0;''', 1)
    section = section.replace('build_prewarm_graph(b, ctx, dev, &n)',
                              'build_prewarm_graph(b, ctx, dev, resources.scratch, &n)', 1)
    # Keep the original post-destroy memory observation and graph-count log.
    section = section.replace('  for (auto e : execs)\n    FOUNDRY_CUDA_CHECK(cudaGraphExecDestroy(e));',
                              '  const size_t num_execs = execs.size();\n  resources.destroy_execs();', 1)
    section = section.replace('          execs.size(), nodes,', '          num_execs, nodes,', 1)
    result = text[:start] + section + text[end:]
    assert 'PrewarmResources resources(' in result
    assert 'p.srcDevice = scratch;' in result
    assert 'resources.destroy_execs();' in result
    path.write_bytes(result.encode())
    receipt = {'source': str(path), 'before_sha256': SOURCE_SHA256,
               'after_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
               'scope': 'kernel + D2D memcpy + memset prewarm; no replay; other nodes unchanged'}
    (root / 'ember-prewarm-patch.json').write_text(json.dumps(receipt, indent=2))
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source_root', type=Path)
    print(json.dumps(apply(parser.parse_args().source_root), indent=2))
