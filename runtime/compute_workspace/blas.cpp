// Preparation/teardown only. Original Torch GEMMs keep their existing dispatch.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <mutex>

int64_t bind_workspace(const at::Tensor& workspace) {
  TORCH_CHECK(workspace.is_cuda() && workspace.scalar_type()==at::kByte && workspace.is_contiguous(),
              "cuBLAS workspace requires contiguous CUDA bytes");
  TORCH_CHECK(workspace.numel()==at::cuda::getChosenWorkspaceSize(),
              "schema workspace must preserve the selected cuBLAS capacity");
  auto handle=at::cuda::getCurrentCUDABlasHandle(false);
  auto stream=c10::cuda::getCurrentCUDAStream().stream();
  auto key=std::make_tuple(static_cast<void*>(handle),static_cast<void*>(stream));
  auto& holder=at::cuda::cublas_handle_stream_to_workspace();
  {
    std::unique_lock lock(holder.mutex);
    TORCH_CHECK(!holder.map.count(key), "bind before this stream's first cuBLAS workspace allocation");
    auto owner=new at::Tensor(workspace);
    at::DataPtr pointer(workspace.data_ptr(),owner,
      [](void* value){delete static_cast<at::Tensor*>(value);},workspace.device());
    holder.map.emplace(key,std::make_pair(std::move(pointer),static_cast<size_t>(workspace.numel())));
  }
  at::cuda::getCurrentCUDABlasHandle();
  return reinterpret_cast<int64_t>(handle);
}

void unbind_workspace(int64_t handle, int64_t stream, int64_t address) {
  auto& holder=at::cuda::cublas_handle_stream_to_workspace();
  std::unique_lock lock(holder.mutex);
  auto key=std::make_tuple(reinterpret_cast<void*>(handle),reinterpret_cast<void*>(stream));
  auto entry=holder.map.find(key);
  // CUDA graph reset clears its stream's Torch workspace cache before resource teardown.
  if (entry==holder.map.end()) return;
  TORCH_CHECK(entry->second.first.get()==reinterpret_cast<void*>(address),
              "cuBLAS workspace owner changed before teardown");
  holder.map.erase(entry);
}

TORCH_LIBRARY(ember_compute_workspace,m) {
  m.def("bind(Tensor workspace) -> int", &bind_workspace);
  m.def("unbind(int handle, int stream, int address) -> ()", &unbind_workspace);
}
