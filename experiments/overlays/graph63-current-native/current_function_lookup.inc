std::vector<CurrentFunctionCandidate> find_current_functions(
    const std::string& symbol) {
  std::vector<CurrentFunctionCandidate> result;
  if (symbol.empty()) return result;
  // The preload must not acquire CUDA driver DT_NEEDED dependencies. Resolve
  // these from the same driver handle as the rest of the hook at call time.
  get_real_dlsym();
  void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NODELETE);
  if (!driver) return result;
  auto current_context = reinterpret_cast<decltype(&cuCtxGetCurrent)>(
      try_load_symbol(driver, "cuCtxGetCurrent"));
  auto module_function = reinterpret_cast<decltype(&cuModuleGetFunction)>(
      try_load_symbol(driver, "cuModuleGetFunction"));
  auto library_kernel = reinterpret_cast<decltype(&cuLibraryGetKernel)>(
      try_load_symbol(driver, "cuLibraryGetKernel"));
  if (!current_context || !module_function || !library_kernel) {
    dlclose(driver);
    return result;
  }
  CUcontext context = nullptr;
  if (current_context(&context) != CUDA_SUCCESS || !context) {
    dlclose(driver);
    return result;
  }

  std::vector<std::pair<std::variant<CUmodule, CUlibrary>, uint64_t>> loaded;
  module_or_library_handle_to_hash.cvisit_all([&](const auto& pair) {
    loaded.emplace_back(pair.first, pair.second);
  });
  for (const auto& [binary_handle, binary_hash] : loaded) {
    std::visit([&](auto current) {
      using Handle = std::decay_t<decltype(current)>;
      if constexpr (std::is_same_v<Handle, CUmodule>) {
        CUfunction function = nullptr;
        if (module_function(&function, current, symbol.c_str()) == CUDA_SUCCESS
            && function) {
          result.push_back({binary_hash, reinterpret_cast<uintptr_t>(current),
                            reinterpret_cast<uintptr_t>(function), false});
        }
      } else {
        CUkernel kernel = nullptr;
        if (library_kernel(&kernel, current, symbol.c_str()) == CUDA_SUCCESS
            && kernel) {
          result.push_back({binary_hash, reinterpret_cast<uintptr_t>(current),
                            reinterpret_cast<uintptr_t>(kernel), true});
        }
      }
    }, binary_handle);
  }
  std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
    return std::tie(a.binary_hash, a.binary_handle, a.function_handle,
                    a.library_kernel) <
           std::tie(b.binary_hash, b.binary_handle, b.function_handle,
                    b.library_kernel);
  });
  result.erase(std::unique(result.begin(), result.end(),
                           [](const auto& a, const auto& b) {
                             return a.binary_hash == b.binary_hash &&
                                    a.binary_handle == b.binary_handle &&
                                    a.function_handle == b.function_handle &&
                                    a.library_kernel == b.library_kernel;
                           }), result.end());
  dlclose(driver);
  return result;
}
