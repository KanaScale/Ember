#include <ATen/cuda/CUDAContextLight.h>
#include <torch/library.h>
#include <shared_mutex>
#include <vector>

std::vector<std::vector<int64_t>> snapshot() {
  std::vector<std::vector<int64_t>> result;
  auto append = [&](at::cuda::WorkspaceMapWithMutex& holder, int64_t kind) {
    std::shared_lock lock(holder.mutex);
    for (const auto& [key, value] : holder.map) {
      result.push_back({kind, reinterpret_cast<int64_t>(std::get<0>(key)),
        reinterpret_cast<int64_t>(std::get<1>(key)),
        reinterpret_cast<int64_t>(value.first.get()), static_cast<int64_t>(value.second),
        static_cast<int64_t>(value.first.device().index())});
    }
  };
  append(at::cuda::cublas_handle_stream_to_workspace(), 0);
  append(at::cuda::cublaslt_handle_stream_to_workspace(), 1);
  return result;
}

TORCH_LIBRARY(ember_blas_audit, m) {
  m.def("snapshot() -> int[][]", &snapshot);
}
