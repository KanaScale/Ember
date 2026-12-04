// Included in the qualified FlashInfer norm header, inside flashinfer::norm.
// No graph or kernel launch is performed by this descriptor producer.
struct EmberNormDescriptor {
  uint64_t function = 0;
  cudaLaunchConfig_t config{};
  std::vector<std::vector<uint8_t>> arguments;
};

template <typename Kernel, typename... Args>
cudaError_t EmberDescribeNorm(EmberNormDescriptor* result, const cudaLaunchConfig_t& config,
                              Kernel kernel, Args... args) {
  cudaKernel_t function = nullptr;
  auto status = cudaGetKernel(&function, reinterpret_cast<const void*>(kernel));
  if (status != cudaSuccess) return status;
  result->function = reinterpret_cast<uint64_t>(function);
  result->config = config;
  result->config.attrs = nullptr;  // never retain stack launch attributes
  auto append = [&](const auto& value) {
    const auto* p = reinterpret_cast<const uint8_t*>(&value);
    result->arguments.emplace_back(p, p + sizeof(value));
  };
  (append(args), ...);
  return cudaSuccess;
}
