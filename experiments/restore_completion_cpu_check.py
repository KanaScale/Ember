"""Exercise the patched Runtime's actual completion primitive without any CUDA calls."""
import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    header = (args.runtime_source/'include/CUDAGraphInternal.h').read_text()
    primitive = header[header.index('struct GraphBuildCompletion {'):header.index('struct PendingGraphLoads {')]
    source = '''#include <future>
#include <atomic>
#include <thread>
#include <cassert>
#include <chrono>
#include <stdexcept>
''' + primitive + '''
int main() {
  using namespace std::chrono_literals;
  GraphBuildCompletion first, later;
  first.finish();
  assert(first.ready.wait_for(0ms) == std::future_status::ready);
  assert(later.ready.wait_for(0ms) == std::future_status::timeout);
  auto error = std::make_exception_ptr(std::runtime_error("later graph failed"));
  first.finish(error); later.finish(error);
  first.ready.get();
  bool raised = false;
  try { later.ready.get(); } catch (const std::runtime_error&) { raised = true; }
  assert(raised);
  for (int i=0; i<500; ++i) {
    GraphBuildCompletion racing;
    std::thread a([&] { racing.finish(); });
    std::thread b([&] { racing.finish(error); });
    a.join(); b.join();
    assert(racing.ready.wait_for(0ms) == std::future_status::ready);
    try { racing.ready.get(); } catch (const std::runtime_error&) {}
  }
}
'''
    cpp, binary = args.output/'completion.cpp', args.output/'completion'
    cpp.write_text(source)
    subprocess.run(['c++', '-std=c++17', '-pthread', '-O2', str(cpp), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
    print('Per-graph early readiness, later failure and 500 racing publishers passed')


if __name__ == '__main__':
    main()
