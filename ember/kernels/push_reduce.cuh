// SPDX-License-Identifier: Apache-2.0
// Adapted from SGLang b8eab207d843333be3a5a6739678dd59fe47e89a,
// python/sglang/kernels/jit/csrc/distributed/custom_all_reduce.cuh.
// Ember change: peer/epoch addresses live in a framework-owned device table,
// rebuilt before LOAD, rather than being embedded in captured launch arguments.
#include "distributed/custom_all_reduce.cuh"

namespace sglang {
template <typename T, uint32_t W>
__global__ void ember_push_kernel(const T* input, T* output, uint32_t n,
                                 uint32_t rank, const PushWorkSpace<W>* table) {
  using namespace device;
  constexpr uint32_t V = 16 / (sizeof(T) * 2);
  using Vec = AlignedVector<packed_t<T>, V>;
  using Lamport = distributed::LamportTrait<T, V * 2, 4>;
  const auto tid = (blockIdx.x + gridDim.x * (threadIdx.x / kWarpThreads)) * kWarpThreads
                   + threadIdx.x % kWarpThreads;
  const auto stride = blockDim.x * gridDim.x;
  const auto epoch = distributed::PushEpoch<W>{*table};
  void* push[W];
  void* poll[W];
  #pragma unroll
  for (uint32_t i = 0; i < W; ++i) {
    push[i] = epoch.slot_ptr(i, rank);
    poll[i] = epoch.slot_ptr(rank, i);
  }
  for (auto j = tid; j < n; j += stride) {
    Vec v;
    v.load(input, j);
    Lamport::clear_pos_zero(v.data());
    #pragma unroll
    for (uint32_t i = 0; i < W; ++i) ptx::st_relaxed_16B(v, push[i], j);
  }
  Vec zero;
  Lamport::fill_pos_zero(zero.data());
  for (auto j = tid; j < n; j += stride) {
    Vec v[W];
    do {
      bool pending = false;
      #pragma unroll
      for (uint32_t i = 0; i < W; ++i) ptx::ld_relaxed_16B(v[i], poll[i], j);
      #pragma unroll
      for (uint32_t i = 0; i < W; ++i) pending |= Lamport::has_pos_zero(v[i].data());
      if (!pending) break;
    } while (true);
    const auto sum = reduce_vec(v);
    sum.store(output, j);
    #pragma unroll
    for (uint32_t i = 0; i < W; ++i) ptx::st_global_16B(zero, poll[i], j);
  }
  __syncthreads();
  epoch.commit();
}

template <typename T, uint32_t W>
struct EmberPush {
  using TensorView = tvm::ffi::TensorView;
  static int64_t workspace_size() { return sizeof(PushWorkSpace<W>); }
  static void initialize(host::distributed::CommunicatorRef comm, TensorView table, int64_t capacity) {
    auto ws = comm->get_push_obj().template get_workspace<W>(capacity);
    CHECK_CUDA(cudaMemcpy(table.data_ptr(), &ws, sizeof(ws), cudaMemcpyHostToDevice));
  }
  static void run(TensorView input, TensorView output, TensorView table, int64_t rank, int64_t blocks) {
    auto stream = host::LaunchKernel::resolve_device(input.device());
    const auto n = static_cast<uint32_t>(input.numel() * sizeof(T) / 16);
    host::LaunchKernel(blocks, choose_block_size(n), stream)(ember_push_kernel<T, W>,
        static_cast<const T*>(input.data_ptr()), static_cast<T*>(output.data_ptr()), n,
        static_cast<uint32_t>(rank), static_cast<const PushWorkSpace<W>*>(table.data_ptr()));
  }
};
}
