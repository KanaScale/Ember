// Bind complete current arguments or owned CUDA nodes into an offline layout.
// No captured pointer scanning or interpretation of opaque parameter fields.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <limits>
#include <cuda.h>
namespace py=pybind11;
static void require(bool value,const char* what) { if(!value) throw py::value_error(what); }
static uint32_t u32(const char* p) {uint32_t v;std::memcpy(&v,p,4);return v;}
template<class T> static void put(char* p,T v) {std::memcpy(p,&v,sizeof(v));}
static uint64_t integer(py::handle v) {
  require(PyLong_CheckExact(v.ptr()),"ABI field must be an integer");
  return py::cast<uint64_t>(v);
}
static void cuda_check(CUresult r) {require(r==CUDA_SUCCESS,"current CUDA node parameter query failed");}
static py::dict metadata(uint64_t handle) {
  CUDA_KERNEL_NODE_PARAMS p{};
  cuda_check(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(handle),&p));
  require(bool(p.kernelParams)!=bool(p.extra),"current parameter packing missing or ambiguous");
  CUfunction func=p.func;
  if(!func&&p.kern)cuda_check(cuKernelGetFunction(&func,p.kern));
  const char* name=nullptr;cuda_check(cuFuncGetName(&name,func));
  py::dict result;
  result["native_parameter_node"]=handle;
  result["function_name"]=name;
  result["library_kernel"]=bool(p.kern);
  if(p.kern) {
    CUlibrary library=nullptr;cuda_check(cuKernelGetLibrary(&library,p.kern));
    result["binary_handle"]=reinterpret_cast<uint64_t>(library);
    result["function_handle"]=reinterpret_cast<uint64_t>(p.kern);
  } else {
    CUmodule module=nullptr;cuda_check(cuFuncGetModule(&module,func));
    result["binary_handle"]=reinterpret_cast<uint64_t>(module);
    result["function_handle"]=reinterpret_cast<uint64_t>(func);
  }
  result["geometry"]=std::vector<unsigned>{p.blockDimX,p.blockDimY,p.blockDimZ,p.gridDimX,p.gridDimY,p.gridDimZ,p.sharedMemBytes};
  std::vector<int> attrs;
  for(auto id:{CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
              CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH,
              CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT,CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH}) {
    int v=0;cuda_check(cuFuncGetAttribute(&v,id,func));attrs.push_back(v);
  }
  result["function_attributes"]=attrs;
  return result;
}
static py::tuple bind(py::bytes program,py::dict kernels,py::dict patches) {
  std::string tape=program;
  require(tape.size()>=56 && tape.substr(0,8)=="EMABI001","invalid ABI program header");
  const auto count=u32(tape.data()+8), index_bytes=u32(tape.data()+12);
  const auto param_bytes=u32(tape.data()+16), extra_bytes=u32(tape.data()+20);
  require(count<=1000000 && uint64_t(56)+uint64_t(count)*168+index_bytes==tape.size(),"invalid ABI program extent");
  require(param_bytes<=1u<<28 && extra_bytes<=1u<<28,"ABI parameter extent too large");
  std::string entries=tape.substr(56,uint64_t(count)*168), indexes=tape.substr(56+uint64_t(count)*168);
  std::string params(param_bytes,0),extras(extra_bytes,0),strings;
  std::map<std::string,std::pair<uint32_t,uint32_t>> names;
  py::list records;
  size_t kernel_count=0,patch_count=0;
  for(uint32_t i=0;i<count;++i) {
    char* entry=entries.data()+size_t(i)*168;
    const auto id=u32(entry);const auto kind=uint8_t(entry[4]);
    py::int_ key(id);
    if(kind!=0) {
      require(kind==1||kind==3||kind==4,"unsupported offline ABI node kind");
      require(patches.contains(key),"missing current non-kernel parameters");
      py::handle value=patches[key];require(PyBytes_CheckExact(value.ptr()),"current patch must be bytes");
      std::string patch=py::cast<std::string>(value);
      require(patch.size()==(kind==1?48:8),"invalid current non-kernel parameter extent");
      std::memcpy(entry+8,patch.data(),patch.size());++patch_count;continue;
    }
    require(kernels.contains(key),"missing current kernel");++kernel_count;
    py::tuple row=py::cast<py::tuple>(kernels[key]);
    require(row.size()==2,"invalid current kernel owner tuple");
    py::dict record=py::cast<py::dict>(row[0]);py::object owner=py::reinterpret_borrow<py::object>(row[1]);
    const bool current=py::hasattr(owner,"current_launch")&&owner.attr("current_launch").ptr()==Py_True;
    auto geometry=py::cast<py::sequence>(record["geometry"]),attrs=py::cast<py::sequence>(record["function_attributes"]);
    require(geometry.size()==7&&attrs.size()==6,"invalid current launch schema");
    for(int j=0;j<7;++j) {
      uint64_t v=integer(geometry[j]);require(v<=UINT32_MAX&&(j==6||v>0),"invalid current launch geometry");
      require(current||u32(entry+8+j*4)==v,"current launch differs from offline plan");put<uint32_t>(entry+8+j*4,uint32_t(v));
    }
    for(int j=0;j<6;++j) {
      require(PyLong_CheckExact(attrs[j].ptr()),"invalid function attribute type");
      auto v=py::cast<int64_t>(attrs[j]);require(v>=INT32_MIN&&v<=INT32_MAX,"invalid function attribute");
      require(current||int32_t(u32(entry+52+j*4))==v,"current attributes differ from offline plan");put<int32_t>(entry+52+j*4,int32_t(v));
    }
    require(PyUnicode_Check(record["function_name"].ptr()),"invalid current symbol type");
    std::string symbol=py::cast<std::string>(record["function_name"]);
    require(!symbol.empty()&&symbol.find('\0')==std::string::npos,"invalid current symbol");
    auto found=names.find(symbol);
    if(found==names.end()) {found=names.emplace(symbol,std::make_pair(uint32_t(strings.size()),uint32_t(symbol.size()))).first;strings+=symbol;strings.push_back(0);}
    const auto hash=integer(record["binary_hash"]),function=integer(record["function_handle"]);
    require(function>0&&PyBool_Check(record["library_kernel"].ptr()),"invalid current function handle/type");
    put<uint64_t>(entry+36,hash);put<uint32_t>(entry+44,found->second.first);put<uint32_t>(entry+48,found->second.second);
    const auto start=u32(entry+128),nargs=u32(entry+132),extra_start=u32(entry+136),extent=u32(entry+140);
    if(record.contains("native_parameter_node")) {
      CUDA_KERNEL_NODE_PARAMS p{};
      cuda_check(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(integer(record["native_parameter_node"])),&p));
      require(extent ? (p.extra&&!p.kernelParams) : (p.kernelParams&&!p.extra),"current parameter packing changed");
      const char* buffer=nullptr;size_t buffer_size=0;
      if(extent) {
        unsigned k=0;
        for(;k<4&&p.extra[k]!=CU_LAUNCH_PARAM_END;k+=2) {
          if(p.extra[k]==CU_LAUNCH_PARAM_BUFFER_POINTER) buffer=static_cast<const char*>(p.extra[k+1]);
          else if(p.extra[k]==CU_LAUNCH_PARAM_BUFFER_SIZE) {require(p.extra[k+1]!=nullptr,"null extra size");buffer_size=*static_cast<size_t*>(p.extra[k+1]);}
          else require(false,"unsupported current extra tag");
        }
        require(p.extra[k]==CU_LAUNCH_PARAM_END&&buffer&&buffer_size==extent&&uint64_t(extra_start)+extent<=extras.size(),"current extra ABI mismatch");
      }
      CUfunction func=p.func;if(!func&&p.kern)cuda_check(cuKernelGetFunction(&func,p.kern));
      require(function==(p.kern?reinterpret_cast<uint64_t>(p.kern):reinterpret_cast<uint64_t>(func)),"current parameter function changed");
      require(nargs>0&&uint64_t(start)+uint64_t(nargs)*8<=indexes.size(),"invalid offline direct argument index");
      for(uint32_t j=0;j<nargs;++j) {
        size_t offset=0,size=0;cuda_check(cuFuncGetParamInfo(func,j,&offset,&size));
        auto dst=u32(indexes.data()+start+j*8),expected=u32(indexes.data()+start+j*8+4);
        require(size==expected&&size>0,"current direct parameter ABI mismatch");
        if(extent) {
          require(offset==dst&&uint64_t(dst)+size<=extent,"current extra span differs from offline ABI");
          std::memcpy(extras.data()+extra_start+dst,buffer+dst,size);
        } else {
          require(p.kernelParams[j]&&uint64_t(dst)+size<=params.size(),"invalid direct parameter extent");
          std::memcpy(params.data()+dst,p.kernelParams[j],size);
        }
      }
      size_t offset=0,size=0;
      require(cuFuncGetParamInfo(func,nargs,&offset,&size)!=CUDA_SUCCESS,"current direct parameter ABI has extra arguments");
      records.append(py::make_tuple(id,hash,symbol,record["binary_sha256"],function,record["library_kernel"],owner));
      continue;
    }
    auto arguments=py::cast<py::sequence>(record["arguments"]);
    require(nargs>0&&arguments.size()==nargs&&uint64_t(start)+uint64_t(nargs)*8<=indexes.size(),"current argument count differs from offline ABI");
    require(PyBytes_CheckExact(record["extra"].ptr()),"current extra must be bytes");
    auto extra=py::cast<py::bytes>(record["extra"]);
    const char* extra_data=PyBytes_AS_STRING(extra.ptr());size_t extra_size=PyBytes_GET_SIZE(extra.ptr());
    require(extra_size==extent,"current extra extent differs from offline ABI");
    size_t cursor=0;
    for(uint32_t j=0;j<nargs;++j) {
      py::dict arg=py::cast<py::dict>(arguments[j]);
      const auto offset=u32(indexes.data()+start+j*8),size=u32(indexes.data()+start+j*8+4);
      require(size>0&&integer(arg["size"])==size,"current parameter size differs from offline ABI");
      if(extent) {
        require(offset>=cursor&&uint64_t(offset)+size<=extent&&integer(arg["offset"])==offset,"current extra span differs from offline ABI");
        require(!arg.contains("bytes")||arg["bytes"].is_none(),"extra ABI contains duplicate parameter bytes");
        for(size_t k=cursor;k<offset;++k)require(extra_data[k]==0,"nonzero extra ABI padding");
        cursor=offset+size;
      } else {
        require(arg.contains("bytes")&&PyBytes_CheckExact(arg["bytes"].ptr()),"missing complete current parameter bytes");
        auto blob=py::cast<py::bytes>(arg["bytes"]);
        require(PyBytes_GET_SIZE(blob.ptr())==size&&uint64_t(offset)+size<=params.size(),"invalid current parameter extent");
        std::memcpy(params.data()+offset,PyBytes_AS_STRING(blob.ptr()),size);
      }
    }
    if(extent) {
      require(uint64_t(extra_start)+extent<=extras.size(),"invalid extra destination");
      for(size_t k=cursor;k<extent;++k)require(extra_data[k]==0,"nonzero trailing extra ABI padding");
      std::memcpy(extras.data()+extra_start,extra_data,extent);
    }
    records.append(py::make_tuple(id,hash,symbol,record["binary_sha256"],function,record["library_kernel"],owner));
  }
  require(kernel_count==kernels.size()&&patch_count==patches.size(),"current ABI coverage mismatch");
  return py::make_tuple(py::bytes(strings),py::bytes(entries),py::bytes(indexes),py::bytes(params),py::bytes(extras),py::tuple(records),names.size());
}
PYBIND11_MODULE(ember_abi_program_native,m) {m.def("bind",&bind);m.def("metadata",&metadata);}
