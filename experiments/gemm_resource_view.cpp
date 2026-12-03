// Borrow current, validated VMM storage; this function never allocates GPU memory.
#include <torch/extension.h>
#include <cuda.h>
#include <unordered_map>


void checked(CUresult result) {
  TORCH_CHECK(result == CUDA_SUCCESS, "CUDA graph parameter query failed: ", int(result));
}

std::vector<uint64_t> ordered_nodes(uint64_t graph_handle) {
  auto graph=reinterpret_cast<CUgraph>(graph_handle);
  size_t count=0,edge_count=0;
  checked(cuGraphGetNodes(graph,nullptr,&count));
  std::vector<CUgraphNode> nodes(count);
  checked(cuGraphGetNodes(graph,nodes.data(),&count));
  checked(cuGraphGetEdges(graph,nullptr,nullptr,nullptr,&edge_count));
  std::vector<CUgraphNode> from(edge_count),to(edge_count);
  std::vector<CUgraphEdgeData> edge_data(edge_count);
  checked(cuGraphGetEdges(graph,from.data(),to.data(),edge_data.data(),&edge_count));
  std::unordered_map<CUgraphNode,size_t> index;
  for (size_t i=0;i<count;++i) index[nodes[i]]=i;
  std::vector<std::vector<size_t>> successors(count);
  std::vector<size_t> degrees(count,0),ready;
  for (size_t i=0;i<edge_count;++i) {
    size_t a=index.at(from[i]),b=index.at(to[i]);
    successors[a].push_back(b);++degrees[b];
  }
  for (size_t i=0;i<count;++i) if (!degrees[i]) ready.push_back(i);
  std::vector<uint64_t> output;size_t visited=0;
  while (!ready.empty()) {
    TORCH_CHECK(ready.size()==1,"operator lowering requires an unambiguous dependency order");
    size_t i=ready.back();ready.pop_back();++visited;
    CUgraphNodeType type;checked(cuGraphNodeGetType(nodes[i],&type));
    if (type==CU_GRAPH_NODE_TYPE_KERNEL || type==CU_GRAPH_NODE_TYPE_MEMSET)
      output.push_back(reinterpret_cast<uint64_t>(nodes[i]));
    else TORCH_CHECK(type==CU_GRAPH_NODE_TYPE_EVENT_RECORD && visited==1,"unsupported operator graph node");
    for (size_t next:successors[i]) if (--degrees[next]==0) ready.push_back(next);
  }
  TORCH_CHECK(visited==count,"operator graph contains a dependency cycle");
  return output;
}

pybind11::dict kernel_record(uint64_t handle) {
  CUDA_KERNEL_NODE_PARAMS p{};
  auto node = reinterpret_cast<CUgraphNode>(handle);
  CUgraphNodeType type;
  checked(cuGraphNodeGetType(node,&type));
  if (type==CU_GRAPH_NODE_TYPE_MEMSET) {
    CUDA_MEMSET_NODE_PARAMS m{};
    checked(cuGraphMemsetNodeGetParams(node,&m));
    pybind11::dict params;
    params["dst"]=m.dst;params["elementSize"]=m.elementSize;
    params["height"]=m.height;params["pitch"]=m.pitch;
    params["value"]=m.value;params["width"]=m.width;
    pybind11::dict result;result["type"]="MemsetNode";result["params"]=params;
    return result;
  }
  TORCH_CHECK(type==CU_GRAPH_NODE_TYPE_KERNEL,"unsupported operator node type");
  checked(cuGraphKernelNodeGetParams(node, &p));
  CUfunction func = p.func;
  if (!func && p.kern) checked(cuKernelGetFunction(&func, p.kern));
  const char* name = nullptr;
  checked(cuFuncGetName(&name, func));
  pybind11::dict out;
  out["function_name"] = name;
  if (p.kern) {
    CUlibrary library = nullptr;
    checked(cuKernelGetLibrary(&library, p.kern));
    TORCH_CHECK(library != nullptr, "operator kernel has no current CUDA library");
    out["binary_handle"] = reinterpret_cast<uint64_t>(library);
    out["library_kernel"] = true;
    out["function_handle"] = reinterpret_cast<uint64_t>(p.kern);
  } else {
    CUmodule module = nullptr;
    checked(cuFuncGetModule(&module, func));
    TORCH_CHECK(module != nullptr, "operator function has no current CUDA module");
    out["binary_handle"] = reinterpret_cast<uint64_t>(module);
    out["library_kernel"] = false;
    out["function_handle"] = reinterpret_cast<uint64_t>(func);
  }
  // Foundry v2 BinKernelNode serializes block dimensions before grid dimensions.
  out["geometry"] = std::vector<unsigned>{p.blockDimX, p.blockDimY, p.blockDimZ,
      p.gridDimX, p.gridDimY, p.gridDimZ, p.sharedMemBytes};
  const CUfunction_attribute attr_ids[] = {
      CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
      CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
      CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
      CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH,
      CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT,
      CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH};
  std::vector<int> function_attributes;
  for (auto attr : attr_ids) {
    int value = 0;
    checked(cuFuncGetAttribute(&value, attr, func));
    function_attributes.push_back(value);
  }
  out["function_attributes"] = function_attributes;
  pybind11::list arguments;
  for (size_t i=0, offset=0, size=0;
       cuFuncGetParamInfo(func, i, &offset, &size)==CUDA_SUCCESS; ++i) {
    pybind11::dict arg;
    arg["offset"] = offset; arg["size"] = size;
    if (p.kernelParams) arg["bytes"] = pybind11::bytes(static_cast<char*>(p.kernelParams[i]),size);
    arguments.append(arg);
  }
  out["arguments"] = arguments;
  const char* buffer = nullptr; size_t bytes = 0;
  if (p.extra) for (int i=0; p.extra[i]!=CU_LAUNCH_PARAM_END;) {
    void* key=p.extra[i++]; void* value=p.extra[i++];
    if (key==CU_LAUNCH_PARAM_BUFFER_POINTER) buffer=static_cast<char*>(value);
    else if (key==CU_LAUNCH_PARAM_BUFFER_SIZE) bytes=*static_cast<size_t*>(value);
    else TORCH_CHECK(false,"unsupported extra argument tag");
  }
  out["extra"] = buffer ? pybind11::bytes(buffer,bytes) : pybind11::bytes();
  CUkernelNodeAttrValue attr{};
  checked(cuGraphKernelNodeGetAttribute(node, CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION, &attr));
  out["cluster"] = std::vector<unsigned>{attr.clusterDim.x,attr.clusterDim.y,attr.clusterDim.z};
  return out;
}

pybind11::dict current_function_record(uint64_t handle, bool library_kernel) {
  TORCH_CHECK(handle != 0, "current function handle required");
  CUfunction func = reinterpret_cast<CUfunction>(handle);
  if (library_kernel)
    checked(cuKernelGetFunction(&func, reinterpret_cast<CUkernel>(handle)));
  const char* name = nullptr;
  checked(cuFuncGetName(&name, func));
  pybind11::dict out;
  out["function_name"] = name;
  out["function_handle"] = handle;
  out["library_kernel"] = library_kernel;
  if (library_kernel) {
    CUlibrary library = nullptr;
    checked(cuKernelGetLibrary(&library, reinterpret_cast<CUkernel>(handle)));
    TORCH_CHECK(library != nullptr, "current kernel has no CUDA library");
    out["binary_handle"] = reinterpret_cast<uint64_t>(library);
  } else {
    CUmodule module = nullptr;
    checked(cuFuncGetModule(&module, func));
    TORCH_CHECK(module != nullptr, "current function has no CUDA module");
    out["binary_handle"] = reinterpret_cast<uint64_t>(module);
  }
  const CUfunction_attribute attr_ids[] = {
      CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
      CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
      CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
      CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH,
      CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT,
      CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH};
  std::vector<int> attrs;
  for (auto attr : attr_ids) {
    int value = 0;
    checked(cuFuncGetAttribute(&value, attr, func));
    attrs.push_back(value);
  }
  out["function_attributes"] = attrs;
  pybind11::list params;
  for (size_t i = 0, offset = 0, size = 0;
       cuFuncGetParamInfo(func, i, &offset, &size) == CUDA_SUCCESS; ++i) {
    params.append(pybind11::make_tuple(offset, size));
  }
  out["parameter_spans"] = params;
  return out;
}

at::Tensor borrow_bf16(uint64_t address, std::vector<int64_t> sizes,
                       std::vector<int64_t> strides, int device) {
  TORCH_CHECK(address && sizes.size() == 2 && strides.size() == 2 && device >= 0,
              "invalid matrix view");
  TORCH_CHECK(sizes[0] > 0 && sizes[1] > 0 && strides[0] > 0 && strides[1] > 0,
              "invalid matrix geometry");
  // The framework/arena owns storage through graph destruction. Callers validate
  // owner, generation and extent before borrowing; no saved pointer is trusted.
  return at::from_blob(reinterpret_cast<void*>(address), sizes, strides,
                      at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA, device));
}

at::Tensor borrow_tensor(uint64_t address, std::vector<int64_t> sizes,
                          std::vector<int64_t> strides, int device, std::string dtype) {
  TORCH_CHECK(address && !sizes.empty() && sizes.size()<=4 && sizes.size()==strides.size() && device>=0,
              "invalid tensor view");
  for (size_t i=0;i<sizes.size();++i) TORCH_CHECK(sizes[i]>0 && strides[i]>0,"invalid tensor geometry");
  at::ScalarType scalar;
  if (dtype=="bfloat16") scalar=at::kBFloat16;
  else if (dtype=="float32") scalar=at::kFloat;
  else if (dtype=="int32") scalar=at::kInt;
  else if (dtype=="int64") scalar=at::kLong;
  else TORCH_CHECK(false,"unsupported tensor dtype");
  return at::from_blob(reinterpret_cast<void*>(address),sizes,strides,
      at::TensorOptions().dtype(scalar).device(at::kCUDA,device));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("borrow_bf16", &borrow_bf16);
  m.def("kernel_record", &kernel_record);
  m.def("current_function_record", &current_function_record);
  m.def("borrow_tensor", &borrow_tensor);
  m.def("ordered_nodes", &ordered_nodes);
}
