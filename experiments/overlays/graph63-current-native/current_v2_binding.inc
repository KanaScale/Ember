struct CurrentNativeGraph {
  py::object sections_owner;
  ember::ValidatedCurrentV2Graph validated;
  ember::ResolvedCurrentV2Functions functions;
  std::shared_ptr<foundry::CUDAGraph> graph;
  py::object replay_guard = py::none();

  CurrentNativeGraph(py::object owner, ember::ValidatedCurrentV2Graph&& image,
                     ember::ResolvedCurrentV2Functions&& handles,
                     std::shared_ptr<foundry::CUDAGraph> built)
      : sections_owner(std::move(owner)), validated(std::move(image)),
        functions(std::move(handles)), graph(std::move(built)) {}

  ~CurrentNativeGraph() {
    if (graph) {
      // The owner is retained until after the graph/exec is destroyed.
      (void)cudaDeviceSynchronize();
      graph.reset();
    }
  }

  void replay() {
    TORCH_CHECK(graph != nullptr, "current graph already closed");
    sections_owner.attr("require_live")();
    functions.require_live();
    graph->replay();
  }

  void set_replay_guard(py::object guard) {
    TORCH_CHECK(graph != nullptr, "current graph already closed");
    TORCH_CHECK(replay_guard.is_none(), "current replay guard already installed");
    TORCH_CHECK(PyCallable_Check(guard.ptr()), "current replay guard required");
    sections_owner.attr("require_live")();
    guard();
    replay_guard = std::move(guard);
  }

  void replay_fast() {
    TORCH_CHECK(graph != nullptr, "current graph already closed");
    TORCH_CHECK(!replay_guard.is_none(), "current replay guard missing");
    replay_guard();
    functions.require_live();
    graph->replay();
  }

  void close() {
    if (!graph) return;
    C10_CUDA_CHECK(cudaDeviceSynchronize());
    graph.reset();
    replay_guard = py::none();
  }
};

static std::shared_ptr<CurrentNativeGraph> build_current_v2_graph(
    py::object sections_owner, foundry::MempoolId_t pool, size_t expected_cursor) {
  py::tuple payload = sections_owner.attr("native_payload")().cast<py::tuple>();
  TORCH_CHECK(payload.size() == 3, "invalid current v2 native payload");
  std::string image = payload[0].cast<std::string>();
  auto hashes = payload[1].cast<std::vector<uint64_t>>();
  auto records = payload[2].cast<py::tuple>();
  auto validated = ember::make_current_v2_direct_graph(
      reinterpret_cast<const uint8_t*>(image.data()), image.size(),
      hashes.data(), hashes.size());

  auto retained = std::make_shared<py::object>(sections_owner);
  std::map<std::pair<uint64_t, std::string>, ember::CurrentFunctionLease> unique;
  for (auto value : records) {
    py::tuple row = py::cast<py::tuple>(value);
    TORCH_CHECK(row.size() == 7, "invalid current CUDA function record");
    ember::CurrentFunctionLease lease;
    lease.binary_hash = row[1].cast<uint64_t>();
    lease.symbol = row[2].cast<std::string>();
    lease.binary_sha256 = row[3].cast<std::string>();
    lease.handle = row[4].cast<uintptr_t>();
    lease.library_kernel = row[5].cast<bool>();
    lease.module_owner = retained;
    // All records share one validated section owner. Its require_live checks
    // every node/function once; repeating that full scan per distinct symbol
    // makes a 1,095-node graph quadratic at native resolution.
    lease.require_live = [] {};
    auto key = std::make_pair(lease.binary_hash, lease.symbol);
    auto found = unique.find(key);
    if (found == unique.end()) {
      unique.emplace(std::move(key), std::move(lease));
    } else {
      TORCH_CHECK(found->second.binary_sha256 == lease.binary_sha256 &&
                      found->second.handle == lease.handle &&
                      found->second.library_kernel == lease.library_kernel,
                  "current CUDA function identity changed within graph");
    }
  }
  std::vector<ember::CurrentFunctionLease> leases;
  leases.reserve(unique.size());
  for (auto& pair : unique) leases.push_back(std::move(pair.second));
  auto functions = ember::resolve_current_v2_functions(validated, leases);
  sections_owner.attr("require_live")();
  auto graph = foundry::CUDAGraph::build_current_direct_binary(
      validated, functions, pool, expected_cursor);
  sections_owner.attr("require_live")();
  return std::make_shared<CurrentNativeGraph>(
      std::move(sections_owner), std::move(validated),
      std::move(functions), std::move(graph));
}

