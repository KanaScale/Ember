  static tvm::ffi::Array<int64_t> ember_describe(
      const tvm::ffi::TensorView q, const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView q_weight, const tvm::ffi::TensorView k_weight, float eps) {
    host::EmberLaunchSink sink;
    {
      host::ScopedEmberLaunchSink scoped(sink);
      run(q, k, q_weight, k_weight, eps);
    }
    if (!sink.function || sink.arguments.size() != 1 ||
        sink.arguments[0].size() != sizeof(QKNormParams))
      throw std::runtime_error("QKNorm did not emit one complete launch");
    const auto nq = static_cast<int64_t>(q.shape()[1]);
    const auto delta = -2 * nq * kHeadDim;
    const auto& c = sink.config;
    tvm::ffi::Array<int64_t> wire{
        3, static_cast<int64_t>(sink.function),
        c.gridDim.x, c.gridDim.y, c.gridDim.z,
        c.blockDim.x, c.blockDim.y, c.blockDim.z,
        static_cast<int64_t>(c.dynamicSmemBytes), sink.pdl ? 1 : 0, 1,
        static_cast<int64_t>(sizeof(QKNormParams))};
    for (auto byte : sink.arguments[0]) wire.push_back(byte);
    wire.push_back(4);
    // Explicit fields of the backend's own QKNormParams, never byte scanning.
    for (const auto [role, offset, bias] : std::array<std::array<int64_t, 3>, 4>{
             std::array<int64_t, 3>{0, offsetof(QKNormParams, q), 0},
             std::array<int64_t, 3>{1, offsetof(QKNormParams, k), delta},
             std::array<int64_t, 3>{2, offsetof(QKNormParams, q_weight), 0},
             std::array<int64_t, 3>{3, offsetof(QKNormParams, k_weight), 0}}) {
      wire.push_back(role); wire.push_back(offset); wire.push_back(bias);
    }
    return wire;
  }

