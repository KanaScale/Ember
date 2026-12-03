std::shared_ptr<CUDAGraph> CUDAGraph::build_current_direct_binary(
    const ember::ValidatedCurrentV2Graph& validated,
    const ember::ResolvedCurrentV2Functions& functions, MempoolId_t pool,
    size_t expected_cursor) {
  TORCH_CHECK(pool.first != 0 || pool.second != 0,
              "current graph requires an explicit nonempty pool");
  TORCH_CHECK(!(pool.first && pool.second), "invalid current graph pool");
  const auto& file = validated.file_;
  const auto* nodes = file.node_table();
  const auto& resolved = functions.nodes();
  std::vector<std::variant<CUfunction, CUkernel>> handles(file.header.num_nodes);
  size_t kernel_index = 0;
  for (uint32_t index = 0; index < file.header.num_nodes; ++index) {
    if (nodes[index].type != binary_format::NODE_KERNEL) continue;
    TORCH_CHECK(kernel_index < resolved.size() &&
                    resolved[kernel_index].node_id == nodes[index].node_id &&
                    resolved[kernel_index].handle != 0,
                "current function table differs at node ", nodes[index].node_id);
    const auto& current = resolved[kernel_index++];
    if (current.library_kernel)
      handles[index] = reinterpret_cast<CUkernel>(current.handle);
    else
      handles[index] = reinterpret_cast<CUfunction>(current.handle);
  }
  TORCH_CHECK(kernel_index == resolved.size(),
              "current function table contains unconsumed kernels");
  functions.require_live();
  TORCH_CHECK(expected_cursor != 0 &&
                  foundry::get_current_alloc_offset() == expected_cursor,
              "current graph TLS VMM cursor differs from Framework");

  CUcontext ctx = nullptr;
  C10_CUDA_DRIVER_CHECK(cuCtxGetCurrent(&ctx));
  TORCH_CHECK(ctx != nullptr, "current graph has no CUDA context");
  CUdevice device = -1;
  C10_CUDA_DRIVER_CHECK(cuCtxGetDevice(&device));
  TORCH_CHECK(device == c10::cuda::current_device(),
              "current graph context/device differs from Framework");

  auto graph = std::make_shared<CUDAGraph>(true);
  graph->loaded_graph_resources_ = std::make_unique<LoadedGraphResources>();
  graph->capture_dev_ = c10::cuda::current_device();
  graph->mempool_id_ = pool;
  prepare_on_demand_graph_binary(file, graph, ctx, nullptr, 0, &handles);

  GraphTemplate tmpl{};
  BuildTiming timing{};
  try {
    build_template_graph_binary(file, *graph, ctx, &tmpl, &timing);
  } catch (...) {
    if (tmpl.cuGraph) cuGraphDestroy(tmpl.cuGraph);
    throw;
  }
  auto shared = std::make_shared<SharedGraphExec>();
  shared->graph = tmpl.cuGraph;
  shared->ordered_nodes = std::move(tmpl.ordered_nodes);
  shared->ctx = ctx;
  shared->current_params_id = 0;
  graph->on_demand_data_->shared_exec = shared;
  instantiate_shared_template(*shared);
  graph->bind_shared_exec();
  functions.require_live();
  return graph;
}

