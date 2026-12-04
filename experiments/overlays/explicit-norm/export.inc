// This export shares dispatch, kernel definitions and argument construction
// with the normal RMSNorm/FusedAddRMSNorm functions in the same translation unit.
#include <tvm/ffi/container/array.h>
#include <cmath>
#include <type_traits>

tvm::ffi::Array<int64_t> ember_norm_descriptor(bool fused, int64_t dtype, int64_t device,
    int64_t batch, int64_t width, int64_t input_stride, int64_t output_stride,
    double epsilon, bool pdl) {
  TVM_FFI_ICHECK(batch > 0 && batch <= UINT32_MAX && width > 0 && width <= UINT32_MAX);
  TVM_FFI_ICHECK(input_stride >= width && input_stride <= UINT32_MAX);
  TVM_FFI_ICHECK(output_stride >= width && output_stride <= UINT32_MAX);
  TVM_FFI_ICHECK(dtype == 0 || dtype == 1);  // float16 / bfloat16
  TVM_FFI_ICHECK(std::isfinite(epsilon) && epsilon > 0);
  ffi::CUDADeviceGuard guard(static_cast<int>(device));
  norm::EmberNormDescriptor descriptor;
  auto dispatch = [&](auto* typed) {
    using T = std::remove_pointer_t<decltype(typed)>;
    if (fused) return norm::FusedAddRMSNorm<T>(nullptr, nullptr, nullptr,
        batch, width, input_stride, output_stride, epsilon, pdl, nullptr, &descriptor);
    return norm::RMSNorm<T>(nullptr, nullptr, nullptr,
        batch, width, input_stride, output_stride, epsilon, pdl, nullptr, &descriptor);
  };
  const auto status = dtype ? dispatch(static_cast<nv_bfloat16*>(nullptr))
                           : dispatch(static_cast<half*>(nullptr));
  TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
  auto& c = descriptor.config;
  tvm::ffi::Array<int64_t> result{2, static_cast<int64_t>(descriptor.function),
      c.gridDim.x, c.gridDim.y, c.gridDim.z, c.blockDim.x, c.blockDim.y, c.blockDim.z,
      static_cast<int64_t>(c.dynamicSmemBytes), pdl ? 1 : 0,
      static_cast<int64_t>(descriptor.arguments.size())};
  // Resource roles: 0=input, 1=output/residual, 2=weight; -1=backend scalar.
  int roles[3] = {0, fused ? 1 : 2, fused ? 2 : 1};
  for (size_t i = 0; i < descriptor.arguments.size(); ++i) {
    result.push_back(i < 3 ? roles[i] : -1);
    result.push_back(descriptor.arguments[i].size());
    for (auto byte : descriptor.arguments[i]) result.push_back(byte);
  }
  return result;
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(ember_norm_descriptor, ember_norm_descriptor);
