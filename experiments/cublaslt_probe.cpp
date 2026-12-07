#include <cublasLt.h>
#include <vector>
#include <cstdint>

struct Plan {
  cublasLtHandle_t handle;
  cublasLtMatmulDesc_t operation;
  cublasLtMatrixLayout_t weight, input, output;
  std::vector<cublasLtMatmulHeuristicResult_t> choices;
};

extern "C" void* make_plan(int m, int n, int k, size_t workspace, int count) {
  auto p = new Plan;
  if(cublasLtCreate(&p->handle)) return nullptr;
  cublasLtMatmulDescCreate(&p->operation,CUBLAS_COMPUTE_32F,CUDA_R_32F);
  cublasOperation_t transpose=CUBLAS_OP_T;
  cublasLtMatmulDescSetAttribute(p->operation,CUBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose));
  cublasLtMatrixLayoutCreate(&p->weight,CUDA_R_16BF,k,n,k);
  cublasLtMatrixLayoutCreate(&p->input,CUDA_R_16BF,k,m,k);
  cublasLtMatrixLayoutCreate(&p->output,CUDA_R_16BF,n,m,n);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace,sizeof(workspace));
  p->choices.resize(count);
  int actual=0;
  auto status=cublasLtMatmulAlgoGetHeuristic(p->handle,p->operation,p->weight,p->input,
      p->output,p->output,pref,count,p->choices.data(),&actual);
  cublasLtMatmulPreferenceDestroy(pref);
  if(status) return nullptr;
  p->choices.resize(actual);
  return p;
}

extern "C" int plan_count(Plan* p) { return p->choices.size(); }
extern "C" int execute(Plan* p,int choice,void* weight,void* input,void* output,
                        void* workspace,size_t bytes,void* stream) {
  float alpha=1.0f,beta=0.0f;
  return cublasLtMatmul(p->handle,p->operation,&alpha,weight,p->weight,input,p->input,
      &beta,output,p->output,output,p->output,&p->choices.at(choice).algo,workspace,bytes,
      reinterpret_cast<cudaStream_t>(stream));
}
extern "C" void destroy_plan(Plan* p) {
  cublasLtMatrixLayoutDestroy(p->weight);cublasLtMatrixLayoutDestroy(p->input);
  cublasLtMatrixLayoutDestroy(p->output);cublasLtMatmulDescDestroy(p->operation);
  cublasLtDestroy(p->handle);delete p;
}
